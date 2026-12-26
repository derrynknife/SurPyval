r"""The generalised gammas in a GeneralizedF's likelihood-ratio region.

A GeneralizedF at P = 0 is a generalised gamma, and an end of a bound can be
one. The searches in the four parameters can stop short of it, as the
likelihood is level in :math:`\ln P` there: the upper end of a 95% bound on a
survival was 0.2396 on 25 lives, where the region reaches 0.2486. In the three
parameters that are left the region is smooth, but can be in pieces, at Q of
either sign.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize

#: The P at which the family is the generalised gamma, to the last digit.
_NONE = 1e-20

#: The Q at which the best law is looked for as a place to search from, and
#: the most places that an extreme is searched for from.
_PLACES = ((0.3, 1.0, 2.0, 4.0, 8.0), (-0.3, -1.0, -2.0, -4.0, -8.0))
_STARTS = 3

#: How much more likely than the most likely law a law can be: what it says
#: beyond that is not its likelihood.
_NO_BETTER = 1.0


class GammaEdge:
    """The generalised gammas with a negative log-likelihood of ``most`` or
    less, ``neg_ll`` being the GeneralizedF's, and the ranges of a function
    over them. ``best`` is the ``(mu, sigma, Q)`` of the most likely."""

    def __init__(
        self,
        neg_ll: Callable[[npt.NDArray], float],
        best: npt.NDArray,
        most: float,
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
        self._sizes: dict[int, npt.NDArray] = {}
        #: The ranges of ``mu`` in it
        self.ranges_of_mu = self.ranges(lambda theta: float(theta[0]))

    def _elsewhere(self) -> list[npt.NDArray]:
        """The best laws at each of ``_PLACES`` that are in the region, each
        looked for from the one before it."""
        found = []
        for side in _PLACES:
            # (past a Q of 1 it is sigma times Q that the data say)
            at = self.at[:2] + [0.0, np.log(max(abs(self.at[2]), 1.0))]
            for Q in side:

                def fallen(v: npt.NDArray, Q: float = Q) -> float:
                    return -self._room(np.array([v[0], v[1], Q]))

                best = minimize(
                    fallen,
                    at,
                    method="Nelder-Mead",
                    options={"xatol": 1e-2, "fatol": 1e-2, "maxiter": 200},
                )
                at = best.x
                if best.fun <= 0:
                    found.append(np.array([*at, Q]))
        return found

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
        """Ranges of the values of ``psi(theta)`` that the laws have: each
        from that of one of the ``places`` to the furthest that sequential
        quadratic programming finds from it."""
        seen = np.array([psi(self.member(u)) for u in self.places])
        out = []
        for side in (-1.0, 1.0):
            ranked = np.where(np.isfinite(seen), side * seen, -np.inf)
            for k in np.argsort(-ranked, kind="stable")[:_STARTS]:
                first, most = float(seen[k]), float(ranked[k])
                if not np.isfinite(first):
                    continue
                u = self._climb(psi, side, int(k))
                value = side * float(psi(self.member(u)))
                if self._room(u) >= 0 and value > most:
                    most = value
                low, high = sorted((first, side * most))
                out.append((low, high))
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
