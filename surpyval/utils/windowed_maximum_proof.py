r"""Whether a regression on units seen through windows has a maximum, beyond
what :func:`~surpyval.utils.no_maximum_proof.prove` tells by itself.

The regressions are those whose ``z`` is linear in every number fitted,
:math:`z = a + b y + \gamma' Z`, with ``y`` the log age or the age, under the
law of a Weibull or a Gumbel (``"cloglog"``) or of a LogNormal or a Normal
(``"probit"``). A unit entered at ``l`` (or was watched from the start), was
still running at ``s``, had failed by ``e``, and would only be known of if it
failed by ``r``.

Where no direction of the parameters raises the likelihood for ever (the
linear programme's question), the likelihood can still rise as the law spreads
out, ``b`` to 0. The hazard then tends to a constant :math:`r = \exp(x'k)` in
``y`` for a Weibull and to :math:`\max(x'k, 0)` for a LogNormal, with
:math:`x = (1, Z)`, and the log-likelihood to

.. math::
    \sum_{exact} \log r - \sum r\,(s - l)
    + \sum_{ranges} \log(1 - e^{-r (e - s)}),

which is concave in ``k``. Its highest value is the number a fit has to beat.

- The slope in ``b`` (or :math:`b^2`) from there, if above 0, proves that
  there is a maximum (:func:`_slope`).
- Without covariates, let ``K(u)`` be the slope in the weight of the hazard
  :math:`\max(y - u, 0)`. The log-likelihood is concave in the hazard, and both
  laws have a hazard that rises and is convex: a constant and a sum of such
  pieces. So if ``K`` is below 0 for every ``u`` no law reaches the flat one,
  and there is no maximum (:func:`_no_rising_hazard_is_better`).
- A LogNormal whose every unit is an exact failure has a log-likelihood that
  is concave in :math:`(b k, b^2)`, windows that end included, so there the
  slope settles it both ways (:func:`_ended`).
- A LogNormal with failures and running units, and covariates that only name
  groups, has none if in every group the failures' mean ``y`` is not above the
  middle of the time watched (:func:`_early_in_every_group`).

Where no failure is exact the law can also gather at an age that every range
holds: every unit is then certain, or, where some ranges only touch there, as
likely as the share that failed among them (:func:`_touching`).

Every comparison is made with the ages on [0, 1], and has a margin that goes
by the size of the terms compared and by the rounding of the ages.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import erfcx

from surpyval.utils.law_above_the_limit import law_above
from surpyval.utils.linalg import finite_svd

from .no_maximum_proof import (
    Model,
    Proof,
    Rows,
    _age,
    _exact_direction,
    _look,
    _none_there,
    _Programme,
    _programme,
    _push,
)

#: Nothing is told of a comparison closer than this share of its terms.
_MARGIN = 1e-10
#: The least that a likelihood has to bend in each direction at a point taken
#: for its top, as a share of what it bends in all (:func:`_top`); and for the
#: top to be a firm one.
_LEAST_BEND, _FIRM_BEND = 1e-14, 1e-10
#: The most that a step from there may still promise, as a share of the value.
_LEFT = 1e-17
#: What a slope taken there has to be below 0 by for data to be refused, with
#: covariates, beside what the point can be off by: a share of its terms.
_CLEAR = 1e-6
#: The most that a step from a law with units held at the rate 0 may gain, a
#: unit (:func:`_held_right`).
_FLOOR = 1e-16
#: A rate this small beside the largest is at the corner of ``max(x'k, 0)``.
_CORNER = 1e-7

Array = npt.NDArray
#: A concave function's value, slope and second slope at a point; a value of
#: minus infinity (and no slopes) where it is not defined.
Concave = Callable[[Array], tuple[float, Array, Array]]


class _Top(NamedTuple):
    """A point taken for the top of a concave function (:func:`_top`)."""

    k: Array
    #: Whether the function bends well in every direction there.
    firm: bool = True
    #: What a whole step from there still promises, ``s' B^-1 s``.
    missing: float = 0.0
    #: The curvature ``B`` there. (None with one number, or at a corner.)
    bend: Array | None = None

    def near(self, X: Array, turns: Array) -> bool:
        """Whether the top is near for certain. ``turns`` is, for each row,
        how fast its term's bend can fall (:func:`_turns`). With ``A =
        max(turns (x' B^-1 x)^0.5) missing^0.5`` at most a half there is a
        top, at most ``2 log 2 = 1.39`` times the root of ``missing`` away as
        ``B`` measures it, and the function rises by as many times
        ``missing`` at the most (Lemma E1 of "The end of a climb",
        docs/proofs/truncated.rst)."""
        if self.bend is None:
            return self.k.size == 1
        reach = np.sum(X * np.linalg.solve(self.bend, X.T).T, axis=1)
        with np.errstate(invalid="ignore"):
            A = float(np.max(turns**2 * reach)) * max(self.missing, 0.0)
        return A <= 0.25

    def ceiling(self, value: float) -> float:
        """The most that the function is anywhere, being ``value`` here."""
        return value + 1.5 * max(self.missing, 0.0)

    def none(self, slope: float, seen: Seen) -> bool:
        """Whether the slope at the top itself, as a law of exact failures
        begins to gather, is below 0 for certain: ``slope`` is that here, as
        a share of its terms.

        That is off by at most 5.4 times the root of ``missing`` over the
        least weight below 1, where that root is at most 1/40 (Lemma E2, for
        the flat law of a LogNormal and for windows that end). Rounding has
        no bound written out: ``_CLEAR`` is for it, and that the top is
        ``firm``."""
        if self.bend is None:
            return slope < -seen.margin
        least = min(1.0, float(np.min(seen.n)))
        away = float(np.sqrt(max(self.missing, 0.0) / least))
        if away > 1.0 / 40.0:  # (what the bound asks)
            return False
        return self.firm and slope < -max(seen.margin, _CLEAR) - 8.0 * away


class Seen(NamedTuple):
    """What each unit says, in ``y`` on [0, 1]."""

    #: Still running at ``s`` and failed by ``e`` (infinite: still running),
    #: seen from ``l`` (minus infinity: from the start) to ``r``.
    s: Array
    e: Array
    l: Array  # noqa: E741
    r: Array
    #: ``(1, Z)``, the covariates in their own spread; how many units.
    X: Array
    n: Array
    #: The share of its terms by which a sum can be off.
    margin: float
    #: What the log-likelihood of the ages is above that of these ``y``.
    shift: float

    @property
    def exact(self) -> Array:
        return self.s == self.e

    @property
    def failed(self) -> Array:
        return np.isfinite(self.e)

    @property
    def late(self) -> Array:
        return np.isfinite(self.l)

    @property
    def lived(self) -> Array:
        """Which units were seen running for a while."""
        return np.isfinite(self.s) & (self.s > self.l)

    @property
    def watched(self) -> Array:
        """How long the late units were seen running for (0 for others)."""
        with np.errstate(invalid="ignore"):
            return np.where(self.lived & self.late, self.s - self.l, 0.0)

    @property
    def width(self) -> Array:
        """How long the range is in which a unit failed, from the age it was
        last seen running at (0 for others)."""
        in_range = self.failed & ~self.exact & np.isfinite(self.s)
        with np.errstate(invalid="ignore"):
            return np.where(in_range, self.e - self.s, 0.0)

    def kept(self, keep: Array) -> Seen:
        """These units without those not in ``keep``."""
        return self._replace(
            s=self.s[keep],
            e=self.e[keep],
            l=self.l[keep],
            r=self.r[keep],
            X=self.X[keep],
            n=self.n[keep],
        )


def _seen(model: Model, rows: Rows) -> Seen:
    """The units of ``rows``."""
    late, ends = rows.opens > rows.start, rows.closes < np.inf

    def y(x: Array, known: Array, none: float) -> Array:
        x = np.where(known, x, 1.0)
        return np.where(known, _age(model, rows, x), none)

    entry = y(rows.opens, late, -np.inf)
    s = np.where(rows.has_low, y(rows.low, rows.has_low, 0.0), entry)
    e, r = y(rows.high, rows.has_high, np.inf), y(rows.closes, ends, np.inf)
    every = np.concatenate([s, e, entry, r])
    every = every[np.isfinite(every)]
    low, spread = float(every.min()), float(np.ptp(every)) or 1.0
    size = float(np.max(np.abs(every))) + 1.0
    s, e, entry, r = ((v - low) / spread for v in (s, e, entry, r))
    # (the difference of two ends that are the same age is exactly 0)
    e = np.where(rows.exact, s, e)
    sd = np.std(rows.Z, axis=0)
    Z = (rows.Z - rows.Z.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    X = np.column_stack([np.ones(len(Z)), Z])
    with np.errstate(invalid="ignore"):
        lengths = np.concatenate([s - entry, e - s, r - entry])
    lengths = lengths[np.isfinite(lengths) & (lengths > 0)]
    short = float(lengths.min()) if lengths.size else 1.0
    rounding = 4.0 * np.finfo(float).eps * size / spread
    margin = max(_MARGIN, 100.0 * rounding) + 1e-15 / short
    # the density of the age itself: dy / dx is 1 / x with the log age
    failures = rows.n[rows.exact]
    ages = np.log(rows.high[rows.exact]) if model.log else 0.0
    shift = -float(np.sum(failures * (np.log(spread) + ages)))
    return Seen(s, e, entry, r, X, rows.n, margin, shift)


def _climb(f: Concave, k: Array, steps: int = 200) -> Array | None:
    """The top of the concave ``f``, from ``k``; ``None`` where the search
    does not arrive. (It can stop short of it where ``f`` hardly bends along
    some direction: :func:`_top` is for what an answer rests on.)

    Near the top, what a step promises is lost in the rounding of the
    values of ``f``: the last steps are taken whole, without comparing them,
    for as long as that promise falls."""
    value, slope, bend = f(k)
    best = np.inf
    at = k
    for _ in range(steps):
        damp = 1e-14 * float(np.trace(-bend)) * np.eye(k.size)
        try:
            step = np.linalg.solve(damp - bend, slope)
        except np.linalg.LinAlgError:
            return None
        gain = float(slope @ step)
        if not np.isfinite(gain):
            return None
        if gain <= 0:
            return k
        if gain < 1e-11 * (1.0 + abs(value)):
            if not gain < best:
                return at
            best, at = gain, k
            new = f(k + step)
            if not np.isfinite(new[0]):
                return k
            k = k + step
            value, slope, bend = new
            continue
        size = 1.0
        while True:
            new = f(k + size * step)
            if new[0] >= value + 0.1 * size * gain:
                break
            size *= 0.5
            if size < 1e-14:
                return None
        k, best = k + size * step, np.inf
        value, slope, bend = new
    return None


def _top(f: Concave, k: Array) -> _Top | None:
    """The top of the concave ``f`` from ``k`` (:func:`_climb`), where it can
    be taken for one; else ``None``. What is said of the data rests on it.

    ``_climb`` steps with ``1e-14`` of the curvature's trace added in every
    direction. Where ``f`` bends far less than that along one (two covariates
    that agree to 1e-11), its steps along it are cut to nothing and it stops,
    though ``f`` still rises that way. So two things are looked at there:

    - *The bend.* It is ``_LEAST_BEND`` of its trace in each direction, as
      much as was added: a step was then half of the whole one at least.
    - *What is missing.* What a whole step still promises, without anything
      added, has to be next to nothing. :class:`_Top` says how far away the
      top can then be, and what follows.

    Rounding is not in it: that of ``x'k`` grows as the bend falls, and has no
    bound written out. It was compared with exact slopes, on some 6,000
    samples with weights up to 1e6: with a firm bend none was off by more
    than 1e-10.

    (The regressions leave out a column that the others give to 1e-7, so no
    fit is known that was answered wrongly without this.)"""
    k_top = _climb(f, k)
    if k_top is None or k_top.size == 1:
        # (one number: far out the terms cannot cancel, and the damping is a
        # share of the only curvature there is)
        return None if k_top is None else _Top(k_top)
    value, slope, bend = f(k_top)
    if not bend.size or not np.all(np.isfinite(bend)):
        return None
    least = float(np.linalg.eigvalsh(-bend)[0]) / float(np.trace(-bend))
    if not least >= _LEAST_BEND:
        return None
    missing = float(slope @ np.linalg.solve(-bend, slope))
    if not missing <= _LEFT * (1.0 + abs(value)):
        return None
    return _Top(k_top, least >= _FIRM_BEND, missing, -bend)


def _log_certain(x: Array) -> Array:
    """:math:`\\log(1 - e^{-x})`, for ``x`` above 0."""
    with np.errstate(divide="ignore"):
        return np.where(x < 0.7, np.log(-np.expm1(-x)), np.log1p(-np.exp(-x)))


def _share(x: Array) -> Array:
    """:math:`x / (e^x - 1)`, 1 at 0."""
    safe = np.where(x > 0, np.minimum(x, 700.0), 1.0)
    return np.where(x > 0, safe / np.expm1(safe), 1.0)


# -- the best flat law --------------------------------------------------------


def _flat_cloglog(seen: Seen) -> tuple[float, _Top] | None:
    """The highest value of the flat limit of a Weibull or a Gumbel, over
    units that all entered late, and the ``k`` where it is."""
    X, n, w, E = seen.X, seen.n, seen.watched, seen.width
    exact, ranges = seen.exact, seen.failed & ~seen.exact

    def f(k: Array) -> tuple[float, Array, Array]:
        with np.errstate(over="ignore", invalid="ignore"):
            eta = X @ k
            r = np.exp(eta)
            x = np.where(ranges, r * E, 1.0)
            value = np.where(exact, eta, 0.0) - w * r
            value = value + np.where(ranges, _log_certain(x), 0.0)
            q = np.where(ranges, _share(x), 0.0)
            slope = exact + q - w * r
            bend = q * (1.0 - x - q) - w * r
            total = float(n @ value)
        if not np.isfinite(total):
            return -np.inf, k, np.empty(0)
        return total, X.T @ (n * slope), (X.T * (n * bend)) @ X

    k = np.zeros(X.shape[1])
    k[0] = np.log(n[seen.failed].sum() / float(n @ (w + E)))
    top = _top(f, k)
    return None if top is None else (f(top.k)[0], top)


def _opposed(X: Array, above: Array, below: Array) -> bool:
    """Whether a row ``above`` has the covariates of a row ``below``, so that
    no ``k`` has ``x'k`` above 0 in the one and below 0 in the other."""
    both = {tuple(x) for x in X[above].tolist()}
    return any(tuple(x) in both for x in X[below].tolist())


def _apart(X: Array, above: Array, below: Array) -> Array | None:
    """A ``k`` with ``x'k`` above 0 in the rows ``above`` and below 0 in the
    rows ``below``, well clear of it; ``None`` where none is found, which
    does not say that there is none."""
    from scipy.optimize import linprog

    size = X.shape[1]
    if not (above.any() and below.any()):
        return np.eye(size)[0] * (-1.0 if below.any() else 1.0)
    S = np.vstack([-X[above], X[below]])
    found = linprog(
        np.r_[np.zeros(size), -1.0],
        A_ub=np.column_stack([S, np.ones(len(S))]),
        b_ub=np.zeros(len(S)),
        bounds=[(-1.0, 1.0)] * size + [(None, 1.0)],
        method="highs",
    )
    if found.status != 0 or not found.x[-1] > 1e-6:
        return None
    k = found.x[:size]
    return k if np.all(S @ k < 0) else None


def _held_right(seen: Seen, k: Array, corner: Array) -> bool:
    """Whether the flat law ``k`` of a LogNormal, with the units at the
    ``corner`` held at the rate 0, is the best: whether their pulls balance
    what is left of the slope of the others.

    A late unit still running pulls down with its whole time watched above 0
    and not at all below, so at 0 with any share of that; one that ran from
    the start with any weight, as its rate is not to be above 0; and one found
    failed from the start the other way. What the best shares leave is
    measured by how the terms bend, as what a step would still gain."""
    from scipy.optimize import lsq_linear

    X, n, w = seen.X, seen.n, seen.watched
    P, runs = seen.late & seen.failed, seen.late & ~seen.failed
    eta = np.where(corner, 0.0, X @ k)
    x = np.where(P, eta, 1.0)
    ranges = P & ~seen.exact
    q = np.where(ranges, _share(np.where(ranges, x * seen.width, 1.0)), 1.0)
    pull = np.where(P, q / x - w, np.where(runs & (eta > 0), -w, 0.0))
    # (a unit at the corner by its own time watched: 1 where it has none)
    own = np.where(w > 0, w, 1.0)
    size = n * np.where(P, 1.0 / x**2, np.where(corner, own**2, 0.0))
    try:
        root = np.linalg.cholesky((X.T * size) @ X)
        left = np.linalg.solve(root, X.T @ (n * pull))
        held = np.linalg.solve(root, (X[corner].T * (n * own)[corner]))
    except np.linalg.LinAlgError:
        return False
    sign = np.where(~seen.late & seen.failed, -1.0, 1.0)[corner]
    most = np.where(runs, 1.0, np.inf)[corner]
    # (the terms' own size, as steps are measured)
    found = lsq_linear(held * sign, left, (0.0, most), tol=1e-14)
    gain = float(found.fun @ found.fun)
    return gain <= _FLOOR * float(n.sum())


def _flat_probit(seen: Seen) -> tuple[float, _Top | None] | None:
    """The highest value of the flat limit of a LogNormal or a Normal, and the
    ``k`` where it is: ``x'k`` above 0 at the units that failed, and below at
    those from the start that still run. (Minus infinity, ``None``) where
    no flat law is possible, and ``None`` where it is not known well enough.

    ``max(x'k, 0)`` has a corner at 0, and the best ``k`` often holds some
    running unit's rate there: it is approached through smooth functions, and
    then the units at the corner are held there exactly."""
    X, n, w, E = seen.X, seen.n, seen.watched, seen.width
    new, failed = ~seen.late, seen.failed
    if np.any(new & failed & seen.lived):
        return -np.inf, None
    size = X.shape[1]
    above, below = failed, new & ~failed
    if _opposed(X, seen.late & failed, below):
        return -np.inf, None
    # (found failed and still running from the start, with the same
    # covariates: at ``x'k = 0`` they are as likely as the share of each,
    # while the others follow a flat law, and that value is not known here)
    if _opposed(X, new & failed, below):
        return None
    k = _apart(X, above, below)
    if k is None:
        return None
    P, sure, runs = seen.late & failed, new & failed, seen.late & ~failed
    if not P.any():
        return None
    exact = seen.exact
    eta = X @ k
    k = k * float(n[P].sum() / (n @ ((w + E) * np.maximum(eta, 0.0))))
    unit = float(np.max(np.abs(X @ k)))

    def smooth(eta: Array) -> tuple[Array, Array, Array]:
        """The terms of the late units that failed, and their slopes."""
        r = np.where(P, eta, 1.0)
        ranges = P & ~exact
        x = np.where(ranges, r * E, 1.0)
        q = np.where(ranges, _share(x), 0.0)
        value = np.where(exact, np.log(r), 0.0) - w * r
        value = value + np.where(ranges, _log_certain(x), 0.0)
        slope = np.where(exact, 1.0, q) / r - w
        bend = np.where(exact, -1.0, q * (1.0 - x - q) - q) / r**2
        value, slope, bend = (
            n * np.where(P, v, 0.0) for v in (value, slope, bend)
        )
        return value, slope, bend

    # what a unit is priced for being on the wrong side of 0
    side = np.where(sure, -1.0, np.where(P, 0.0, 1.0))
    for mu in unit * 10.0 ** -np.arange(0.0, 8.5, 0.5):
        stiff = 10.0 * n[P].sum() / unit / np.sqrt(mu / unit)
        price = np.where(runs, n * w, np.where(P, 0.0, n * stiff))

        def priced(
            k: Array, mu: float = mu, price: Array = price
        ) -> tuple[float, Array, Array]:
            eta = X @ k
            if np.any(eta[P] <= 0):
                return -np.inf, k, np.empty(0)
            value, slope, bend = smooth(eta)
            y = side * eta / mu
            with np.errstate(over="ignore"):
                p = 1.0 / (1.0 + np.exp(-y))
            total = value.sum() - price @ (mu * np.logaddexp(0.0, y))
            slope = slope - price * side * p
            bend = bend - price * p * (1.0 - p) / mu
            return float(total), X.T @ slope, (X.T * bend) @ X

        reached = _climb(priced, k, 60)
        k = k if reached is None else reached
    best: tuple[float, _Top] | None = None
    at_corner = np.zeros(n.size, dtype=bool)
    unit = float(np.max(np.abs(X @ k)))
    # (a unit with the covariates of one that failed late is not at the
    # corner, however small its rate: at 0 that failure has no chance)
    rates = {tuple(x) for x in X[P].tolist()}
    beside = np.array([tuple(x) in rates for x in X.tolist()])
    # (and last with none held there)
    for cut in (1e-3, 1e-4, 1e-5, 1e-6, 1e-2, 0.0):
        corner = (np.abs(X @ k) < cut * unit) & ~beside
        V = np.eye(size)
        if corner.any():
            _, held, Vt = finite_svd(X[corner])
            V = Vt[int(np.sum(held > 1e-9)) :].T
        if V.shape[1] == 0:
            continue
        on = runs & ~corner & (X @ k > 0)

        def held_there(
            h: Array, V: Array = V, on: Array = on
        ) -> tuple[float, Array, Array]:
            eta = X @ (V @ h)
            if np.any(eta[P] <= 0):
                return -np.inf, h, np.empty(0)
            value, slope, bend = smooth(eta)
            pull = np.where(on, n * w, 0.0)
            total = float(value.sum() - pull @ eta)
            Y = X @ V
            return total, Y.T @ (slope - pull), (Y.T * bend) @ Y

        start = V.T @ k
        if not np.all((X @ (V @ start))[P] > 0):
            continue
        top = _top(held_there, start)
        if top is None:
            continue
        eta = X @ (V @ top.k)
        eta = np.where(corner, 0.0, eta)
        if np.any(eta[below] > 0) or np.any(eta[sure] < 0):
            continue
        if not corner.any() and np.any((eta > 0)[runs] != on[runs]):
            # (a unit went over to the other side of 0 on the way: this is
            # the top of another function)
            continue
        lost = (n * w * np.maximum(eta, 0.0))[runs]
        value = float(smooth(eta)[0].sum() - lost.sum())
        if best is None or value > best[0]:
            # (nothing is told by a slope at a corner, nor how near it is)
            bend = None if corner.any() else top.bend
            best = value, top._replace(k=V @ top.k, bend=bend)
            at_corner = corner
    if best is not None and at_corner.any():
        # (else the best value may be higher, and is not known)
        if not _held_right(seen, best[1].k, at_corner):
            return None
    return best


# -- what is said from there --------------------------------------------------


def _slope(seen: Seen, link: str, k: Array) -> tuple[float, bool]:
    """How the log-likelihood starts from the flat law ``k``: its slope in
    ``b`` (``"cloglog"``) or in ``b^2`` (``"probit"``), as a share of the size
    of its terms; and whether it is one (not where a unit that need not have
    a hazard is at the corner of ``max(x'k, 0)``)."""
    n, w, E, s, e = seen.n, seen.watched, seen.width, seen.s, seen.e
    entry, exact = seen.l, seen.exact
    ranges = seen.failed & ~exact & seen.late
    lived = seen.lived & seen.late
    with np.errstate(invalid="ignore"):
        before = np.where(lived, 0.5 * (s**2 - entry**2), 0.0)
        within = np.where(ranges, 0.5 * (e**2 - s**2), 0.0)
    eta, clear = seen.X @ k, True
    exact_s = np.where(exact, s, 0.0)
    if link == "cloglog":
        rate = np.where(seen.late, np.exp(eta), 0.0)
        q = np.where(ranges, _share(rate * E), 0.0)
        terms = [exact_s, -rate * before]
        terms.append(np.where(ranges, q * within / np.where(ranges, E, 1), 0))
    else:
        on = (eta > 0) & seen.late
        rate = np.where(on, eta, 1.0)
        q = np.where(ranges & on, _share(rate * E), 0.0)
        terms = [
            np.where(exact & on, exact_s / rate + 1.0 / rate**2, 0.0),
            -np.where(on, before + w / rate, 0.0),
            q / rate * (within / np.where(ranges, E, 1.0) + 1.0 / rate),
        ]
        unsure = ~seen.failed | ~seen.late
        least = np.min(np.abs(eta[unsure]), initial=np.inf)
        clear = bool(least >= _CORNER * np.max(np.abs(eta)))
    size = float(sum(n @ np.abs(term) for term in terms))
    return float(sum(n @ term for term in terms)) / size, clear


def _turns(seen: Seen, link: str, k: Array) -> Array:
    """How fast the bend of each row's term under a flat law can fall from
    that at ``k``: a step of ``d`` in ``x'k`` leaves ``exp(-c |d|)`` of it at
    the least, ``c`` this."""
    eta, ranges = seen.X @ k, seen.failed & ~seen.exact
    if link == "cloglog":
        # (twice, for how the rate changes on the way)
        return np.where(
            ranges, np.maximum(1.0, 2 * np.exp(eta) * seen.width), 1
        )
    late = seen.failed & seen.late
    pace = 2.0 / np.where(late, eta, 1.0)
    # (one still running adds a line, which does not bend)
    return np.where(late, pace + seen.width * ranges, 0.0)


def _no_rising_hazard_is_better(seen: Seen, link: str, k: Array) -> bool:
    """Whether the flat law ``k`` is above every law with a hazard that rises
    and is convex, without covariates and with every unit late: whether
    ``K(u)``, the slope in the weight of the hazard :math:`\\max(y - u, 0)`,
    is below 0 for every ``u`` before the last age, by more than rounding.

    ``K`` is a quadratic between two neighbouring ends of rows, so its
    highest value there is found exactly. It is 0 at the last age ``M``, and
    a number times :math:`(M - u)^2` on the last stretch: that number's sign
    tells."""
    n, s, e, entry = seen.n, seen.s, seen.e, seen.l
    exact, lived = seen.exact, seen.lived
    ranges = seen.failed & ~exact
    rate = float(np.exp(k[0]) if link == "cloglog" else k[0])
    width = np.where(ranges, seen.width, 1.0)
    pull = np.where(ranges, _share(rate * width) / (rate * width), 0.0)
    end = np.where(seen.failed, e, 0.0)

    def beyond(a: Array, u: float) -> Array:
        return 0.5 * np.maximum(a - u, 0.0) ** 2

    def K(u: float) -> tuple[float, float]:
        terms = [
            np.where(exact, np.maximum(s - u, 0.0) / rate, 0.0),
            -np.where(lived, beyond(s, u) - beyond(entry, u), 0.0),
            pull * (beyond(end, u) - beyond(s, u)),
        ]
        size = float(sum(n @ np.abs(term) for term in terms))
        return float(sum(n @ term for term in terms)), size

    def below(value: float, size: float) -> bool:
        return value < -seen.margin * size

    ends = np.unique(np.concatenate([entry, s, e[ranges]]))
    ends = ends[np.r_[True, np.diff(ends) > seen.margin]]
    last = float(ends[-1])
    if np.any(exact & (s >= last - seen.margin)):
        return False
    for a, b in zip(ends[:-2].tolist(), ends[1:-1].tolist()):
        (y0, s0), (y1, s1), (y2, _) = K(a), K(0.5 * (a + b)), K(b)
        bend, tilt = 2.0 * (y0 + y2 - 2.0 * y1), -3.0 * y0 - y2 + 4.0 * y1
        if not below(y0, s0):
            return False
        if bend < 0 and 0 < -tilt / (2.0 * bend) < 1:
            if not below(y0 - tilt**2 / (4.0 * bend), s0 + s1):
                return False
    if not below(*K(float(ends[-2]))):
        return False
    ran = 0.5 * n * (lived & (s >= last - seen.margin))
    failed = 0.5 * n * pull * (ranges & (end >= last - seen.margin))
    return below(float((failed - ran).sum()), float((failed + ran).sum()))


def _early_in_every_group(seen: Seen) -> bool:
    """Whether the covariates only name groups, every unit entered late and
    is an exact failure or still running, and in every group the failures'
    mean ``y`` is not above the middle of the time watched: then there is no
    maximum for a LogNormal either."""
    if np.any(seen.failed & ~seen.exact) or not seen.late.all():
        return False
    rows, group = np.unique(seen.X, axis=0, return_inverse=True)
    if len(rows) != seen.X.shape[1]:
        return False
    n, s, entry = seen.n, seen.s, seen.l
    for g in range(len(rows)):
        at = np.ravel(group) == g
        failed = at & seen.exact
        if not failed.any():
            return False
        mean = float(n[failed] @ s[failed]) / float(n[failed].sum())
        time = float(n[at] @ (s - entry)[at])
        middle = 0.5 * float(n[at] @ (s**2 - entry**2)[at]) / time
        if mean - middle > -10.0 * seen.margin:
            return False
    return True


class _Way(NamedTuple):
    """A limit that laws can run to, and what is proven of it."""

    #: The log-likelihood there (minus infinity: it is no way out).
    value: float
    #: Whether some law is above it, and whether none is.
    rises: bool = False
    top: bool = False
    #: The word for it where it is the ``top`` (``Proof.why``).
    why: str = "late"


#: A way out that is closed: the likelihood falls without end along it.
_CLOSED = _Way(-np.inf)


def _flat(seen: Seen, link: str) -> _Way | None:
    """The law spread out for ever, of units in windows that do not end;
    ``None`` where it is not known."""
    new, alone = ~seen.late, seen.X.shape[1] == 1
    if np.any(new & seen.failed & seen.lived):
        return _CLOSED
    late = seen
    if link == "cloglog" and new.any():
        found, runs = np.any(new & seen.failed), np.any(new & ~seen.failed)
        if runs and (alone or not found):
            # a flat law leaves those running from the start no chance
            return _CLOSED
        if runs or not alone:
            return None
        # those found failed are certain as ``b`` goes to 0
        late = seen.kept(seen.late)
    best = _flat_cloglog(late) if link == "cloglog" else _flat_probit(late)
    if best is None:
        return None
    value, at = best
    if at is None:
        return _CLOSED
    slope, clear = _slope(late, link, at.k)
    early = link == "probit" and _early_in_every_group(seen)
    near = at.near(late.X, _turns(late, link, at.k))
    if at.bend is not None and not (near or early):
        # (the best value may be higher)
        return None
    if at.k.size == 1:
        above = slope > late.margin
    else:
        # one law above every flat one is enough
        above = slope > 0 and near and clear
        above = above and law_above(seen, link, at.k, at.ceiling(value))
    if above and clear:
        return _Way(value, rises=True)
    down = seen.exact.all() and near and at.none(slope, late)
    top = early or (link == "probit" and bool(down))
    if not top and alone and not new.any():
        top = _no_rising_hazard_is_better(seen, link, at.k)
    return _Way(value, top=top)


# -- windows that end ---------------------------------------------------------


def _tilted(seen: Seen, eta: Array) -> tuple[Array, Array, Array, Array]:
    """The log-density of each exact failure under the law
    :math:`e^{-\\eta v}` on its window, and that law's mean, mean square and
    variance."""
    s, low, high = seen.s, seen.l, seen.r
    shut = np.isfinite(low) & np.isfinite(high)
    # the end of the window where the law is highest
    top = np.where(shut, np.where(eta > 0, low, high), 0.0)
    top = np.where(shut, top, np.where(np.isfinite(low), low, high))
    pace = np.where(eta != 0, eta, 1.0)
    value = -np.where(s == top, 0.0, eta * (s - top)) + np.log(np.abs(pace))
    mean = top + 1.0 / pace
    square = top**2 + 2.0 * top / pace + 2.0 / pace**2
    with np.errstate(invalid="ignore"):
        width = np.where(shut, high - low, 1.0)
    near = shut & (np.abs(eta) * width <= 30.0)
    x, weight = np.polynomial.legendre.leggauss(40)
    v = np.where(shut, low, 0.0)[:, None]
    v = v + 0.5 * width[:, None] * (1.0 + x)
    with np.errstate(over="ignore"):
        p = np.exp(-np.where(near, eta, 0.0)[:, None] * (v - top[:, None]))
    p = p * weight
    total = p.sum(axis=1)
    inside = -eta * (s - top) - np.log(0.5 * total * width)
    value = np.where(near, inside, value)
    mean = np.where(near, (p * v).sum(axis=1) / total, mean)
    square = np.where(near, (p * v * v).sum(axis=1) / total, square)
    return value, mean, square, np.maximum(square - mean**2, 1e-300)


def _ended(seen: Seen) -> _Way | None:
    """What is said of a LogNormal (or a Normal) whose every unit is an exact
    failure, seen through a window that may end. The log-likelihood is
    concave in :math:`(b k, b^2)`, so there is at most one peak, and it is
    told by the slope in :math:`b^2` at 0 from the best law
    :math:`e^{-v x'k}` on the windows."""
    rises = seen.late & np.isinf(seen.r)
    falls = ~seen.late & np.isfinite(seen.r)
    if np.any(~seen.late & np.isinf(seen.r)):
        return _CLOSED
    X, n, size = seen.X, seen.n, seen.X.shape[1]
    if _opposed(X, rises, falls):
        return _CLOSED
    k: Array | None = np.zeros(size)
    if rises.any() or falls.any():
        k = _apart(X, rises, falls)
    if k is None:
        # (that the programme finds none proves nothing by itself)
        return None

    def f(k: Array) -> tuple[float, Array, Array]:
        eta = X @ k
        if np.any(eta[rises] <= 0) or np.any(eta[falls] >= 0):
            return -np.inf, k, np.empty(0)
        value, mean, _, variance = _tilted(seen, eta)
        total = float(n @ value)
        if not np.isfinite(total):
            return -np.inf, k, np.empty(0)
        slope = X.T @ (n * (mean - seen.s))
        return total, slope, -(X.T * (n * variance)) @ X

    top = _top(f, k)
    if top is None:
        return None
    square = _tilted(seen, X @ top.k)[2]
    slope = 0.5 * float(n @ (square - seen.s**2))
    size_of = 0.5 * float(n @ (square + seen.s**2))
    slope, value = slope / size_of, f(top.k)[0]
    if size == 1:
        above, below = slope > seen.margin, slope < -seen.margin
    else:
        # (how fast a term's bend changes: a shut window's by its width)
        with np.errstate(divide="ignore", invalid="ignore"):
            open_ = rises | falls
            turns = np.where(open_, 2.0 / np.abs(X @ top.k), seen.r - seen.l)
        if not top.near(X, turns):
            return None
        above = slope > 0
        above = above and law_above(seen, "probit", top.k, top.ceiling(value))
        below = top.none(slope, seen)
    return _Way(value, above, below, why="window")


# -- no exact failure ---------------------------------------------------------


def _all_certain(model: Model, rows: Rows, programme: _Programme) -> bool:
    """Whether some direction makes every unit certain, in exact arithmetic:
    a tighter law about an age that lies inside every range, seen through
    the covariates."""
    from scipy.optimize import linprog

    falls = programme.falls
    size = falls.shape[1]
    if size != programme.basis.shape[0] or programme.law is None:
        return False
    low = np.full(size, -1.0)
    low[programme.law] = 0.0
    found = linprog(
        np.r_[np.zeros(size), -1.0],
        A_ub=np.column_stack([falls, np.ones(len(falls))]),
        b_ub=np.zeros(len(falls)),
        bounds=[*zip(low, np.ones(size)), (None, 1.0)],
        method="highs",
    )
    if found.status != 0 or not found.x[-1] > 1e-6:
        return False
    d = programme.basis @ found.x[:size]
    # (each row is clear of 0 by far more than the exact direction, a
    # fraction next to this one, can move it)
    return _exact_direction(model, rows, programme, d) is not None


def _touching(seen: Seen, link: str) -> _Way | None:
    """The law that gathers at the one age that every range holds, without
    covariates, where some only touch there: those that end there and those
    that start there are as likely as the share of each. Closed where the
    ranges have no age in common, and ``None`` where they have one by so
    little that :func:`_all_certain` does not see it."""
    n, s, e, entry = seen.n, seen.s, seen.e, seen.l
    low, high = np.max(s[seen.lived], initial=-np.inf), np.min(e)
    if low > high + seen.margin:
        return _CLOSED
    if low != high:
        return None
    runs, fails = seen.lived & (s == low), e == high
    a, b = float(n[runs].sum()), float(n[fails].sum())
    value = a * np.log(a / (a + b)) + b * np.log(b / (a + b))
    # what the other ranges say: that a unit still ran before that age (one
    # that failed there may say so too), and that one had failed after it
    before, after = seen.lived & (s < low), seen.failed & (e > high)
    with np.errstate(invalid="ignore"):
        width = np.where(np.isfinite(s), e - s, np.inf)
        ran = np.where(seen.lived, s - entry, np.inf)
    w, E = float(ran[runs].min()), float(width[fails].min())
    margin = seen.margin
    rises = w < E - margin
    if rises:
        # the gain of the shortest stretch that ends there has to beat the
        # loss of every other unit
        need = np.zeros(n.size)
        if link == "probit":
            wide = np.where(np.isfinite(width), width, np.inf)
            half = 0.5 * (wide + w * w / np.where(wide > 0, wide, 1.0))
            need = np.where(wide >= w, w, half)
        gaps = [(low - s)[before] - w, (e - low - need)[after]]
        rises = float(np.min(np.concatenate(gaps), initial=np.inf)) > margin
    top = float(entry[runs].max()) <= float(s[fails].min())
    return _Way(value, rises, top, "touch")


def _one_stretch(seen: Seen) -> bool:
    """Whether the units of each group were all watched over one stretch, the
    same for all of the group (or from the start to one age), and are known
    to have failed in it or to run on, with a law of its own for each group.
    Then only the chance of failing in the stretch counts, and laws of any
    spread give each group the chance that fits it best. (A logistic law of
    the spread ``1 / b`` has a hazard below ``b``, and so a chance below
    :math:`1 - e^{-b w}` in a stretch of the length ``w`` after a late
    entry: there it takes any spread below some number.)"""
    if np.any(seen.exact | (seen.failed & seen.lived)):
        return False
    rows, group = np.unique(seen.X, axis=0, return_inverse=True)
    if len(rows) != seen.X.shape[1]:
        return False
    stretch = np.column_stack([seen.l, np.where(seen.failed, seen.e, seen.s)])
    every = np.column_stack([np.ravel(group), stretch])
    return len(np.unique(every, axis=0)) == len(rows)


def _shared_out(seen: Seen) -> bool:
    """Whether in each group some units failed and some did not."""
    _, group = np.unique(seen.X, axis=0, return_inverse=True)
    some = np.bincount(np.ravel(group), seen.failed)
    return bool(np.all((some > 0) & (some < np.bincount(np.ravel(group)))))


def _coin(seen: Seen, link: str) -> _Way | None:
    """The law spread out for ever where every unit found failed was watched
    from the start, and none was seen running before: those from the start
    are as likely as a binomial regression without the age makes them, and
    those that entered late are certain."""
    from surpyval.univariate.binomial_regression import (
        fit_glm,
        link_pieces,
    )

    first = ~seen.late
    n, X = np.where(first, seen.n, 0.0), seen.X
    hits = np.where(seen.failed, n, 0.0)
    k, value, converged = fit_glm(hits[first], n[first], X[first], link)
    if not converged:
        return None
    eta = X @ k
    log_p, _, ratio, _ = link_pieces(link, eta)
    # (``ratio`` times ``hits - n p`` is the slope in ``z``)
    y = np.where(seen.failed, seen.e, seen.s)
    ages = first * y * ratio * (hits - n * np.exp(log_p))
    hazard = np.exp(eta)
    if link == "probit":
        hazard = np.sqrt(2.0 / np.pi) / erfcx(eta / np.sqrt(2.0))
    lost = seen.n * hazard * seen.watched
    size = float(np.abs(ages).sum() + lost.sum())
    slope = float(ages.sum() - lost.sum())
    return _Way(float(value), slope > seen.margin * size)


def _ranges_alone(seen: Seen, link: str, apart: bool) -> _Way | None:
    """The highest way out of units in windows that do not end, none of them
    an exact failure, that no law makes certain; ``None`` where it is not
    known. ``apart``: it is proven that the ranges have no age in common, seen
    through the covariates."""
    ways: list[_Way | None] = [_CLOSED]
    if not apart:
        if seen.X.shape[1] > 1:
            # some ranges may only touch, seen through the covariates
            return None
        ways = [_touching(seen, link)]
    if np.any(~seen.late & seen.failed & seen.lived):
        ways.append(_CLOSED)
    elif np.any(seen.late & seen.failed):
        ways.append(_flat(seen, link))
    else:
        ways.append(_coin(seen, link))
    known = [way for way in ways if way is not None]
    if len(known) < len(ways):
        return None
    value = max(way.value for way in known)
    if np.isneginf(value):
        return _CLOSED
    near = 1e-12 * (1.0 + abs(value))
    high = [way for way in known if way.value >= value - near]
    top = [way for way in high if way.top]
    return _Way(
        value,
        any(way.rises for way in high),
        bool(top),
        top[0].why if top else "",
    )


# -- the answer ---------------------------------------------------------------


def no_flat_way(rows: Rows) -> bool:
    """Whether two units with the same covariates, or one unit, show that the
    likelihood of a smallest value's law, no window of which ends, does not
    come near its highest as the hazard spreads out over the log of all ages
    (``docs/proofs/truncated_regressions.rst``, Theorem 14 and Corollary 4):
    one that was watched from the start and alive at some age, and one that
    failed, but for one watched from the start and only found failed."""
    started = rows.opens <= rows.start
    alive = started & rows.has_low
    failed = rows.has_high & (rows.has_low | ~started)
    Z = rows.Z if rows.exact_Z is None else rows.exact_Z
    lived = {tuple(z) for z in Z[alive].tolist()}
    return not lived.isdisjoint(tuple(z) for z in Z[failed].tolist())


def windowed_proof(model: Model, rows: Rows) -> Proof | None:
    """What is proven of ``rows``, some of them seen through a window, under
    ``model``: that there is no maximum (``why``), that there is one
    (``exists``), or what a fit has to beat to be one (``to_beat``).
    ``None`` where :func:`~surpyval.utils.no_maximum_proof.prove` says as
    much or more, or where nothing here covers the data."""
    link = model.link
    if rows.windows and model.concave and link == "logit":
        # of these laws only what follows is told, with ``prove``
        seen = _seen(model, rows)
        level = _one_stretch(seen) and _shared_out(seen)
        return Proof("level") if level else None
    if not (rows.windows and model.concave and link in ("cloglog", "probit")):
        return None
    assert link is not None
    exact, ends = rows.exact, rows.closes < np.inf
    if ends.any():
        if link != "probit" or not exact.all():
            return None
    elif link == "cloglog" and np.all(exact | ~rows.has_high):
        # late entry alone, which ``prove`` settles by the slope
        return None
    look = _look(model, rows, False)
    if look.along is None and exact.any():
        look = _look(model, rows, True)
    if look.along is not None:
        return None
    settled = look.none_there
    at_end = exact & (rows.high >= rows.closes)
    if at_end.any():
        # a failure at the very end of its window only has to not move up:
        # the part of the law inside the window piles up there
        falls = rows._replace(exact=exact & ~at_end, has_high=~at_end)
        look = _look(model, falls, False)
        if look.along is None and falls.exact.any():
            look = _look(model, falls, True)
        if look.along is not None:
            return Proof("end", look.moved, look.along)
        settled = look.none_there
    if link == "cloglog" and exact.any() and no_flat_way(rows):
        # (no window ends here; without an exact failure ``settled`` says
        # nothing of a rule that explains every row)
        return Proof(exists=settled)
    seen = _seen(model, rows)
    if ends.any():
        way = _ended(seen)
    elif exact.any():
        way = _flat(seen, link)
    elif np.array_equal(seen.failed, ~seen.late) and not np.any(
        seen.failed & seen.lived
    ):
        # as the law spreads out, those found failed from the start and those
        # that entered late and still run all become certain
        return Proof("entered")
    elif _one_stretch(seen):
        return Proof("level")
    else:
        programme = _programme(model, rows, True)
        apart = _none_there(programme, _push(programme))
        if not apart and _all_certain(model, rows, programme):
            return Proof("law")
        way = _ranges_alone(seen, link, apart)
    if way is None:
        return Proof()
    if way.rises or np.isneginf(way.value):
        return Proof(exists=settled)
    if way.top:
        return Proof(way.why)
    return Proof(to_beat=-(way.value + seen.shift))
