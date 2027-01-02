r"""Whether a GeneralizedF has a maximum likelihood, on rows of every kind (no
truncation), with any counts or weights.

On the log age a member is ``z = log(G1 / G2)``, placed and spread, with
``G1`` and ``G2`` Gamma variables of shapes ``s1`` and ``s2``: a log density of
``s1 z - (s1 + s2) log(1 + e^z) - log B(s1, s2)``. As the shapes run off the
family tends to

- every GeneralizedGamma (``s2`` without bound for ``Q > 0``, ``s1`` for ``Q <
  0``, both for the Normal), and with it to that family's own limits;
- the law with two exponential tails, on either side of an age (both to 0, the
  spread going with them); a power law cut off above and a Pareto law are its
  own limits;
- on left and right censored rows only, the same chance of failure at every
  age.

The best of those is reached, so there is a maximum exactly when a member is as
high. :func:`exists` says "yes" where a member is proven to be above them all.
"No" is said only where no rise in the chance of failure with age rules out
every log-concave law (``_maximum_exists``): the ceiling over the family's two
shapes that it would take is open next to the GeneralizedGammas, where the
family's tails are the heavier and no multiple of a GeneralizedGamma's density
is above them.

**The GeneralizedGammas** are bounded by ``_generalized_gamma_censored``.

**The laws with two tails.** Write ``s = s1 + s2``, ``p = s1 / s``; the law is
the limit of ``s`` to 0 with ``p`` held. Two facts bound its best
log-likelihood ``T(p)`` over the rest:

1. *Along s.* With ``u = s z`` the log density is ``p u - s log(1 + e^{u/s})``
   and a function of ``s`` and ``p`` alone, ``c = -log B(s1, s2) - log s``. The
   first part is jointly concave in ``(s, u)`` (a perspective), so as for the
   GeneralizedGamma the best log-likelihood at ``p`` is ``N c(s)`` plus a
   concave function of ``s``. From two values of ``s`` it is bounded down to
   ``s = 0``, where it is ``T(p)``. (``c`` is convex: ``s^2 c''`` is ``g(s) -
   g(s1) - g(s2)`` with ``g(x) = x^2 psi'(x + 1)``, and ``g(x) / x`` rises, as
   it is the integral of ``y e^{-y} q / (e^{q y} - 1)``, ``q = 1 / x``.)
2. *Along p.* ``T(p) - N log p`` never rises, and ``T(p) - N log(1 - p)`` never
   falls. *Proof.* On the scale on which the law's tails are ``e^{p z}`` and
   ``e^{-(1 - p) z}``, its density is ``p (1 - p)`` at the peak. Let ``a`` and
   ``b`` be the means of ``max(-z, 0)`` and of ``max(z, 0)`` over the rows'
   ranges. At the best place and spread the slope in the spread is 0, which
   says ``p a + (1 - p) b = 1`` (a failure at the peak, where the density has
   a corner, adds 0 to both, whatever its slope there). The slope in ``p`` is
   ``N (1/p - 1/(1 - p) - a + b)``, highest at ``a = 0``, where it is ``N /
   p``, and least at ``b = 0``, where it is ``-N / (1 - p)``. ∎

So between two ``p`` the lower of the two bounds from its ends is highest where
they cross, and past the last on either side ``T`` is at most its bound less
``N`` times the log of what is left. ``p`` is cut until each piece is below the
member."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import betainc, betaln, expit, polygamma, psi

from . import _generalized_gamma_censored as gg
from ._shape_profile import (
    EPS,
    RADIUS,
    Law,
    Rows,
    Scaled,
    Shapes,
    cells,
    flat_law,
    or_less,
    shapes,
    terms,
)


class _TwoShapes(Law):
    """The law of ``w = (z - mean) / sd`` at one ``s``; the shape is the log
    of ``p / (1 - p)``. For ``s`` up to a few units."""

    #: Measured against more digits, and not proven: what is said to be proven
    #: rests on it
    tail = 1e-11
    floor = 1.0

    def __init__(self, s: float):
        self.s = s

    def _of(self, shape: npt.NDArray) -> tuple:
        s1, s2 = self.s * expit(shape), self.s * expit(-shape)
        sd = np.sqrt(polygamma(1, s1) + polygamma(1, s2))
        return s1, s2, psi(s1) - psi(s2), sd

    def log_g(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        s1, s2, mean, sd = self._of(shape)
        z = mean + sd * w
        below = s1 * np.logaddexp(0, -z) + s2 * np.logaddexp(0, z)
        return -below - betaln(s1, s2) + np.log(sd)

    def tails(self, w: npt.NDArray, shape: npt.NDArray) -> tuple:
        s1, s2, mean, sd = self._of(shape)
        z = mean + sd * w
        return self._up_to(s2, s1, -z), self._up_to(s1, s2, z)

    def _up_to(
        self, a: npt.NDArray, b: npt.NDArray, z: npt.NDArray
    ) -> npt.NDArray:
        """The log of the chance up to ``z``, with the shapes ``a`` below and
        ``b`` above; ``nan`` where it can't be had to ``tail``. ``expit(z)``
        next to 1 has lost the digits of what is left, so past 0 it is 1 less
        the chance above, but where that leaves too few digits."""
        log_b = betaln(a, b)
        # (past this a tail's density is a power, to every digit)
        far = 36 + 2 * np.log1p(self.s)
        with np.errstate(all="ignore"):
            below = betainc(a, b, expit(z))
            # (a chance next to the least number held has lost its digits)
            below = np.where(below > 1e-250, np.log(below), np.nan)
            above = np.where(
                z > far,
                np.exp(np.minimum(-b * z - np.log(b) - log_b, 0.0)),
                betainc(b, a, expit(-z)),
            )
            rest = np.where(above < 1 - 1e-3, np.log1p(-above), np.nan)
            # (expit(z) is out by 1e-16 e^z of its distance from 1, and the
            # log of the chance by up to a times that)
            near = np.where(1e-16 * np.exp(z) * a < 1e-12, below, np.nan)
        right = np.where(above < 1 - 1e-3, rest, near)
        left = np.where(z < -far, a * z - np.log(a) - log_b, below)
        return np.where(z > 0, right, left)

    def slope(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        s1, s2, mean, sd = self._of(shape)
        z = mean + sd * w
        return sd * (s1 * expit(-z) - s2 * expit(z))

    def curve(self, w: npt.NDArray, shape: npt.NDArray) -> npt.NDArray:
        _, _, mean, sd = self._of(shape)
        z = mean + sd * w
        return -self.s * sd**2 * expit(z) * expit(-z)

    def pace(self, shape: npt.NDArray) -> npt.NDArray:
        return self._of(shape)[3]

    def size(self, shape: npt.NDArray) -> npt.NDArray:
        s1, s2, mean, sd = self._of(shape)
        terms = np.abs(betaln(s1, s2)) + np.abs(np.log(sd))
        return 2 * terms + self.s * (1 + np.abs(mean))

    def exponents(self, shape: npt.NDArray) -> list[tuple]:
        return []


def _known(s: npt.NDArray, x: float) -> npt.NDArray:
    """``c(s)`` less its limit at 0, ``log(p (1 - p))``, at ``x``, the log of
    ``p / (1 - p)``."""
    p, q = expit(x), expit(-x)
    with np.errstate(all="ignore"):
        c = -betaln(p * s, q * s) - np.log(s) - np.log(p * q)
    return np.where(s > 0, c, 0.0)


#: The values of ``s`` tried in turn, each with the next one up. (A search can
#: fail at one, next to the law's corner, and gives no bound there.)
_SMALL = (0.4, 0.2, 0.1, 0.05, 0.025, 0.0125, 0.006, 0.003, 0.0015)


def _along(
    rows: Rows, x: npt.NDArray, target: float, start: tuple
) -> npt.NDArray:
    """What ``T`` is at most at each ``x``, the log of ``p / (1 - p)``: from
    ever smaller ``s``, until it is well below ``target``."""
    n = rows.units
    rho, a = start
    s, last = 0.8, shapes(_TwoShapes(0.8), rows, x, rho, a, RADIUS)
    best = np.full(len(x), np.inf)
    for small in _SMALL:
        more = shapes(_TwoShapes(small), rows, x, last.rho, last.a, RADIUS)
        k = np.array([small, s])
        for i in range(len(x)):
            pair = Shapes(
                k,
                *(np.array([u[i], v[i]]) for u, v in zip(more[1:], last[1:])),
            )
            xi = float(x[i])
            off = 16 * EPS * n * (4 + 3 * np.abs(np.log(k)) + 2 * abs(xi))
            up = cells(pair, k, lambda t: n * _known(t, xi), off)[0]
            best[i] = min(best[i], up if np.isfinite(up) else np.inf)
        s, last = small, more
        if np.all(best < target):
            break
    return best


def two_tails(rows: Rows, target: float, most: int = 2500) -> float | None:
    """A number below ``target`` that no law with two exponential tails has a
    log-likelihood above; ``None`` where that isn't shown with ``most``
    values of ``p``."""
    n = rows.units
    y = np.concatenate([rows.x, rows.r, rows.l, rows.s, rows.e])

    def start(m: int) -> tuple:
        return np.ones(m), np.full(m, float(np.mean(y)))

    x = np.linspace(-3.0, 3.0, 13)
    with np.errstate(all="ignore"):
        T = _along(rows, x, target, start(len(x)))
        for _ in range(30):
            # Past the ends
            left = T[0] - n * np.log(expit(-x[0]))
            right = T[-1] - n * np.log(expit(x[-1]))
            # Between: T1 + N log(p / p1) and T2 + N log((1 - p) / (1 - p2))
            up = T[:-1] - n * np.log(expit(x[:-1]))
            down = T[1:] - n * np.log(expit(-x[1:]))
            at = np.clip((down - up) / n, x[:-1], x[1:])
            between = np.minimum(
                up + n * np.log(expit(at)), down + n * np.log(expit(-at))
            )
            new = []
            if not left < target:
                new.append([x[0] - 1.0])
            if not right < target:
                new.append([x[-1] + 1.0])
            high = ~(between < target)
            new.append(0.5 * (x[:-1] + x[1:])[high])
            add = np.concatenate(new)
            if not len(add):
                return float(max(left, right, np.max(between)))
            if len(x) + len(add) > most or np.max(np.abs(add)) > 14:
                return None
            if not np.all(T < target):
                # (one of the laws tried may be above it)
                return None
            more = _along(rows, add, target, start(len(add)))
            x, T = np.r_[x, add], np.r_[T, more]
            order = np.argsort(x)
            x, T = x[order], T[order]
    return None


class Verdict(NamedTuple):
    """Whether there is a maximum: as of a GeneralizedGamma."""

    exists: bool | None
    reason: str


def _value(rows: Rows, data: Scaled, params: Any) -> float:
    """The log-likelihood of the member ``(mu, sigma, Q, P)``, less its
    rounding; for shapes up to 1,000."""
    mu, sigma, Q, P = (float(v) for v in params)
    delta = np.sqrt(Q * Q + 2 * P)
    s1 = 2 / (Q * Q + 2 * P + Q * delta)
    s2 = 2 / (Q * Q + 2 * P - Q * delta)
    if not (np.isfinite(s1) and np.isfinite(s2) and max(s1, s2) < 1e3):
        return -np.inf
    law = _TwoShapes(s1 + s2)
    x = np.log(s1 / s2)
    _, _, mean, sd = law._of(np.array([x]))
    # z = log(s1 / s2) + delta (log age - mu) / sigma
    rate = delta * data.spread / sigma
    off = x + delta * (data.least + data.centre - mu) / sigma
    t = terms(
        law,
        rows,
        np.array([x]),
        np.array([rate / sd[0]]),
        np.array([(mean[0] - off) / sd[0]]),
    )
    return float(or_less(t.value - t.error)[0])


def exists(data: Scaled, params: Any) -> Verdict:
    """Whether a GeneralizedF has a maximum likelihood on ``data``, whose rows
    no one age explains and which show a rise in the chance of failure with
    age if they are all left or right censored: ``True`` where the member
    ``params``, ``(mu, sigma, Q, P)``, is above every law that the family
    tends to, else ``None``."""
    rows = data.rows
    n = rows.units
    margin = 1e-9 * max(1.0, n)
    with np.errstate(all="ignore"):
        value = _value(rows, data, params)
        if not np.isfinite(value):
            return Verdict(
                None,
                "the member is next to a GeneralizedGamma, which the family "
                "tends to",
            )
        target = value - margin
        if not flat_law(rows) < target:
            return Verdict(
                None,
                "the member is no higher than the same chance of failure at "
                "every age",
            )
        found = gg.exists(data)
        if found.member is None:
            return Verdict(None, "no GeneralizedGamma was found to compare")
        at = gg.member(data, found.member)
        t = terms(gg._LAW, rows, *(np.array([v]) for v in at))
        best = float(or_less(t.value - t.error)[0])
        shown = gg.ceiling(rows, at, target, max(target - best, 1e-6))
        if shown.highest is None:
            return Verdict(
                None,
                "the member is not shown to be above every GeneralizedGamma, "
                "which the family tends to as P falls to 0",
            )
        if two_tails(rows, target) is None:
            return Verdict(
                None,
                "the member is not shown to be above every law with two "
                "exponential tails, which the family tends to as P grows",
            )
    return Verdict(True, "a member is above every law the family tends to")
