"""A model's functions from its cumulative hazard alone.

The truth a coverage study compares a bound with, worked out here from the
closed form of ``H`` and not by the model whose bounds are checked:
``sf``, ``ff``, ``Hf``, the hazard and the density (``H`` differentiated
by central differences), the quantile (a root), the mean and the
restricted mean (quadrature), and the conditional survival.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq

from surpyval.tests.calibration._montecarlo import process_pool


class Truth:
    """The functions of a life whose cumulative hazard is ``H``.

    ``upper`` is a time by which survival is negligible (the mean's
    integral and the quantile's bracket end there).
    """

    def __init__(self, H: Callable[[float], float], upper: float) -> None:
        self.H = H
        self.upper = upper

    def Hf(self, t: float) -> float:
        return float(self.H(t))

    def sf(self, t: float) -> float:
        return float(np.exp(-self.H(t)))

    def ff(self, t: float) -> float:
        return float(-np.expm1(-self.H(t)))

    def hf(self, t: float) -> float:
        # fourth-order central difference: an error of about 1e-10 of h
        d = 1e-3 * t
        H = self.H
        near, far = H(t + d) - H(t - d), H(t + 2 * d) - H(t - 2 * d)
        return float((8 * near - far) / (12 * d))

    def df(self, t: float) -> float:
        return self.hf(t) * self.sf(t)

    def qf(self, p: float) -> float:
        want = -np.log1p(-p)
        if self.H(0.0) >= want:  # (a share failed at 0)
            return 0.0
        if self.H(self.upper) < want:  # (a share that never fails)
            return float("inf")
        return float(
            brentq(lambda t: self.H(t) - want, 0.0, self.upper, xtol=1e-12)
        )

    def rmst(self, tau: float) -> float:
        # in ten pieces, so that no part of the curve is stepped over
        ends = np.linspace(0.0, tau, 11)
        return float(
            sum(quad(self.sf, a, b)[0] for a, b in zip(ends, ends[1:]))
        )

    def mean(self) -> float:
        assert self.sf(self.upper) < 1e-9, self.sf(self.upper)
        return self.rmst(self.upper)

    def cs(self, x: float, given: float) -> float:
        """Survival for a further ``x`` after ``given``."""
        return float(np.exp(self.H(given) - self.H(given + x)))


def replicates(one: Callable[[Any], Any], jobs: list) -> list:
    """``one(job)`` of every job, in order, on every core."""
    with process_pool() as pool:
        size = max(1, len(jobs) // 200)
        return list(pool.map(one, jobs, chunksize=size))
