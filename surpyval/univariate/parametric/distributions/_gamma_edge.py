r"""The generalised gammas in a GeneralizedF's likelihood-ratio region.

A GeneralizedF at P = 0 is a generalised gamma, and an end of a bound can be
one. The searches in the four parameters can stop short of it, as the
likelihood is level in :math:`\ln P` there: the upper end of a 95% bound on a
survival was 0.2396 on 25 lives, where the region reaches 0.2486. In the three
parameters that are left the region is smooth, but can be in pieces, at Q of
either sign.

As Q runs off with :math:`\sigma Q` held the generalised gammas tend to a law
cut off at one end (``_cut_off_laws``). Where the level allows that law, its
piece of the region has no end in Q, and goes to a sigma of 0.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

from ._cut_off_laws import CutOffLaw

#: The P at which the family is the generalised gamma, to the last digit.
_NONE = 1e-20

#: The Q at which the best law is looked for as a place to search from, and
#: the most places that an extreme is searched for from.
_PLACES = ((0.3, 1.0, 2.0, 4.0, 8.0), (-0.3, -1.0, -2.0, -4.0, -8.0))
_STARTS = 3

#: The furthest that two laws can be apart, in ``asinh(Q)``, and be looked at
#: as neighbours (``GammaEdge._one_piece``): about a doubling of a large Q.
_A_STEP = 0.7

#: The least ``|Q|`` of the law that is looked for next to the one cut off at
#: an end: a deviance of 0.0006 from it on 16 lives.
_FAR = 1e3

#: How much more likely than the most likely law a law can be: what it says
#: beyond that is not its likelihood.
_NO_BETTER = 1.0


class GammaEdge:
    """The generalised gammas with a negative log-likelihood of ``most`` or
    less, ``neg_ll`` being the GeneralizedF's, and the ranges of a function
    over them. ``best`` is the ``(mu, sigma, Q)`` of the most likely, and
    ``limit`` the best law cut off at one end."""

    def __init__(
        self,
        neg_ll: Callable[[npt.NDArray], float],
        best: npt.NDArray,
        most: float,
        limit: CutOffLaw | None = None,
    ) -> None:
        self.neg_ll, self.most = neg_ll, most
        mu, sigma, Q = (float(v) for v in best)
        self.at = np.array([mu, np.log(sigma), Q])
        self.least = float(neg_ll(self.member(self.at))) - _NO_BETTER
        #: Laws in it: the best at some Q, and where it ends in a parameter
        self.places = [self.at]
        self.places += [
            self.at + side * self._reach(self.at, j, side) * np.eye(3)[j]
            for j in range(3)
            for side in (-1.0, 1.0)
        ]
        self.places += self._elsewhere()
        #: The sign of the Q that runs off to a limit in the region, or 0,
        #: and which of the places is on the way there
        self._endless, self._last = 0.0, len(self.places)
        if limit is not None and -limit.log_likelihood < most:
            far = self._next_to(limit)
            if self._room(far) >= 0:
                self.places.append(far)
                self._endless = float(np.sign(far[2]))
        self._sizes: dict[int, npt.NDArray] = {}
        self._pieces: npt.NDArray | None = None
        #: The ranges of ``mu`` in it
        self.ranges_of_mu = self.ranges(lambda theta: float(theta[0]))

    def _next_to(self, limit: CutOffLaw) -> npt.NDArray:
        """A law on the way to the one cut off at an end: Q runs to plus
        infinity for the one up to its cut, and to minus infinity for the one
        from it on, with ``sigma |Q|`` the inverse of its rate."""
        size = max(_FAR, 2.0 * abs(self.at[2]))
        start = np.array([limit.cut, -np.log(limit.rate * size)])
        return self._best_at(-limit.side * size, start)

    def ranges_of(self, j: int) -> list[tuple[float, float]]:
        """The ranges in it of the ``j``-th parameter: ``mu``, ``sigma`` or
        ``Q``. The piece with laws on the way to one cut off at an end has
        every Q further on, and every sigma down to 0."""
        if j == 0:
            return self.ranges_of_mu
        found = self._by_piece(lambda theta: float(theta[j]))
        if self._endless:
            on = int(self._piece_of_each()[self._last])
            low, high = found.get(on, (np.inf, -np.inf))
            if j == 1:
                found[on] = 0.0, max(high, np.exp(self.places[-1][1]))
            elif self._endless > 0:
                found[on] = min(low, self.places[-1][2]), np.inf
            else:
                found[on] = -np.inf, max(high, self.places[-1][2])
        return list(found.values())

    def _elsewhere(self) -> list[npt.NDArray]:
        """The best laws at each of ``_PLACES`` that are in the region, each
        looked for from the one before it."""
        found = []
        for side in _PLACES:
            # (past a Q of 1 it is sigma times Q that the data say)
            at = self.at[:2] + [0.0, np.log(max(abs(self.at[2]), 1.0))]
            for Q in side:
                law = self._best_at(Q, at)
                at = law[:2]
                if self._room(law) >= 0:
                    found.append(law)
        return found

    def _best_at(self, Q: float, start: npt.NDArray) -> npt.NDArray:
        """The most likely law at ``Q``, looked for from the ``(mu,
        ln(sigma))`` of ``start``."""

        def fallen(v: npt.NDArray) -> float:
            return -self._room(np.array([v[0], v[1], Q]))

        best = minimize(
            fallen,
            start,
            method="Nelder-Mead",
            options={"xatol": 1e-2, "fatol": 1e-2, "maxiter": 200},
        )
        return np.array([*best.x, Q])

    def _piece_of_each(self) -> npt.NDArray:
        """A number for each of the places, the same for those that are in
        one piece of the region. The best law and where the region ends about
        it are in one; the places at other Q are each in that of the next Q
        where the region goes on between the two (``_one_piece``)."""
        if self._pieces is None:
            #: (the first seven are the best law and its ends)
            along = [0, *range(7, len(self.places))]
            along.sort(key=lambda k: self.places[k][2])
            pieces = np.zeros(len(self.places), dtype=int)
            for a, b in zip(along, along[1:]):
                apart = not self._one_piece(self.places[a], self.places[b])
                pieces[b] = pieces[a] + apart
            pieces[:7] = pieces[0]
            self._pieces = pieces
        return self._pieces

    def _one_piece(self, u: npt.NDArray, v: npt.NDArray) -> bool:
        """Whether the region goes on from the law ``u`` to ``v``: the best
        laws at the Q between them are in it, and so are those halfway from
        each to the next.

        The way is taken in ``mu``, ``ln(sigma max(|Q|, 1))`` and
        ``asinh(Q)``: past a Q of 1 the data say ``sigma Q``, and the best
        law of 16 lives was at a sigma of 0.002 and a Q of 1000, in one piece
        with those at a sigma of 0.3 and a Q of 8."""

        def there(law: npt.NDArray) -> npt.NDArray:
            size = np.log(max(abs(law[2]), 1.0))
            return np.array([law[0], law[1] + size, np.arcsinh(law[2])])

        def back(at: npt.NDArray) -> npt.NDArray:
            Q = float(np.sinh(at[2]))
            return np.array([at[0], at[1] - np.log(max(abs(Q), 1.0)), Q])

        here, end = there(u), there(v)
        steps = int(np.ceil(abs(end[2] - here[2]) / _A_STEP))
        for q in np.linspace(here[2], end[2], steps + 1)[1:]:
            follows = end
            if q != end[2]:
                start = back(np.array([*here[:2], q]))
                follows = there(self._best_at(start[2], start[:2]))
            for at in ((here + follows) / 2.0, follows):
                if not self._room(back(at)) >= 0:
                    return False
            here = follows
        return True

    def member(self, u: npt.NDArray) -> npt.NDArray:
        """The parameters of the GeneralizedF that is the law ``u``."""
        return np.array([u[0], np.exp(u[1]), u[2], _NONE])

    def _room(self, u: npt.NDArray) -> float:
        """How far inside the region the law ``u`` is. One that is more
        likely than the best, whose likelihood has lost its digits, is
        outside: the climbs follow a function as far as it goes, and one
        went to a sigma of 1e-152, where the log-likelihood of 14 lives was
        3060."""
        neg_ll = float(self.neg_ll(self.member(u)))
        value = self.most - neg_ll
        return value if np.isfinite(value) and neg_ll > self.least else -1e3

    def _size(self, k: int) -> npt.NDArray:
        """How far the region goes from the ``k``-th of the places in each
        parameter: the units in which it is searched from there."""
        if k not in self._sizes:
            self._sizes[k] = np.array(
                [
                    max(self._reach(self.places[k], j, s) for s in (-1.0, 1.0))
                    for j in range(3)
                ]
            )
        return self._sizes[k]

    def _reach(self, start: npt.NDArray, j: int, side: float) -> float:
        way = np.zeros(3)
        way[j] = side
        inside, outside = 0.0, 0.1
        while outside < 50.0 and self._room(start + outside * way) > 0:
            inside, outside = outside, 2.0 * outside
        for _ in range(30):
            middle = (inside + outside) / 2.0
            if self._room(start + middle * way) > 0:
                inside = middle
            else:
                outside = middle
        return max(inside, 1e-8)

    def ranges(
        self, psi: Callable[[npt.NDArray], float]
    ) -> list[tuple[float, float]]:
        """Ranges of the values of ``psi(theta)`` that the laws have: one for
        each piece of the region."""
        return list(self._by_piece(psi).values())

    def _by_piece(
        self, psi: Callable[[npt.NDArray], float]
    ) -> dict[int, tuple[float, float]]:
        """``ranges``, by the number of the piece (``_piece_of_each``): from
        the least to the largest that sequential quadratic programming finds
        from its ``places``. (All between them are of laws in it too, as the
        piece is joined.)

        Each place had its own range, from its value to the furthest found
        from it. The upper end of a 95% bound on sigma was 0.0042 where the
        fit stopped at 0.001: its place's range and that of the one that
        reached 0.8903 did not meet."""
        seen = np.array([psi(self.member(u)) for u in self.places])
        out: dict[int, tuple[float, float]] = {}
        for side in (-1.0, 1.0):
            # (not from one on the way to a limit, where it is level)
            ranked = np.where(np.isfinite(seen), side * seen, -np.inf)
            ranked = ranked[: self._last]
            for k in np.argsort(-ranked, kind="stable")[:_STARTS]:
                first, most = float(seen[k]), float(ranked[k])
                if not np.isfinite(first):
                    continue
                u = self._climb(psi, side, int(k))
                value = side * float(psi(self.member(u)))
                if self._room(u) >= 0 and value > most:
                    most = value
                low, high = sorted((first, side * most))
                piece = int(self._piece_of_each()[k])
                if piece in out:
                    low = min(low, out[piece][0])
                    high = max(high, out[piece][1])
                out[piece] = low, high
        return out

    def _climb(
        self,
        psi: Callable[[npt.NDArray], float],
        side: float,
        k: int,
    ) -> npt.NDArray:
        """The law furthest to one ``side`` that is found from the ``k``-th of
        the places, not less likely than the region's."""
        start, size = self.places[k], self._size(k)
        base = float(psi(self.member(start)))

        def short(v: npt.NDArray) -> float:
            value = float(psi(self.member(start + size * v)))
            return side * (base - value) if np.isfinite(value) else 1e6

        found = minimize(
            short,
            np.zeros(3),
            method="SLSQP",
            jac="3-point",
            constraints={
                "type": "ineq",
                "fun": lambda v: self._room(start + size * v),
            },
            options={"ftol": 1e-10, "maxiter": 60},
        )
        end = start + size * found.x
        if not np.all(np.isfinite(end)):
            return start
        # (as little back towards the start as it takes to be inside)
        out, inside = 0.0, 1.0
        if self._room(end) >= 0:
            return end
        while inside - out > 1e-3 * inside and inside > 1e-12:
            part = (out + inside) / 2.0
            if self._room(end + part * (start - end)) >= 0:
                inside = part
            else:
                out = part
        return end + inside * (start - end)
