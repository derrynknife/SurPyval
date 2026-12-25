"""A model's functions from its cumulative hazard alone.

The truth a coverage study compares a bound with, worked out here from the
closed form of ``H`` and not by the model whose bounds are checked:
``sf``, ``ff``, ``Hf``, the hazard and the density (``H`` differentiated
by central differences), the quantile (a root), the mean and the
restricted mean (quadrature), and the conditional survival.
"""

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq

from surpyval.tests.calibration._montecarlo import (
    check_coverage,
    process_pool,
    smoke_run,
)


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


def check_lines(
    rows: Any,
    labels: list[str],
    nominal: float,
    recorded: Mapping[str, tuple[float, str]] | None = None,
) -> None:
    """``check_coverage`` of each label's ``[truth, lower, upper]`` over the
    replicates (``rows``: replicate, label, 3), every line printed before
    any fails; how many samples gave no bound, or one with no finite end,
    is printed too.

    ``recorded`` holds the lines known to miss the rule, ``{label:
    (coverage, why)}``: a strict expected failure of that line alone. The
    test fails if another line misses, if a recorded one passes (the
    record is out of date), or if it is further from the level than
    recorded. A smoke run compares no record.
    """
    rows = np.asarray(rows, dtype=float)
    assert rows.shape[1:] == (len(labels), 3), rows.shape
    recorded = {} if recorded is None or smoke_run() else dict(recorded)
    recorded = {k: v for k, v in recorded.items() if k in labels}
    problems, excused = [], []
    for k, label in enumerate(labels):
        truth, lower, upper = (rows[:, k, j : j + 1] for j in range(3))
        try:
            check_coverage(lower, upper, truth, nominal, label)
            if label in recorded:
                problems.append(f"{label}: recorded as a miss, now passes")
        except AssertionError as error:
            if label not in recorded:
                problems.append(str(error))
            else:
                was, why = recorded[label]
                now = float(np.mean((lower <= truth) & (truth <= upper)))
                further = (now - nominal) * np.sign(was - nominal)
                if not 0 < further <= abs(was - nominal) + 1e-9:
                    problems.append(f"{error} (recorded: {was:.4f})")
                excused.append(f"{error}. {why}")
        none = int(np.isnan(rows[:, k, 1:]).any(axis=1).sum())
        if none:
            print(f"{label}: no interval in {none} of {len(rows)} samples")
        whole = int(np.isinf(rows[:, k, 1:]).all(axis=1).sum())
        if whole:
            print(f"{label}: no finite end in {whole} of {len(rows)} samples")
    assert not problems, "\n".join(problems)
    if excused:
        pytest.xfail("; ".join(excused))


def with_truth(out: Any, truth: Any) -> np.ndarray:
    """``[lower, upper]`` rows with the one true value of each label put
    before them, for ``check_lines``."""
    out = np.asarray(out, dtype=float)
    truth = np.asarray(truth, dtype=float)
    assert out.shape[1:] == (len(truth), 2), out.shape
    first = np.broadcast_to(truth[:, None], (len(out), len(truth), 1))
    return np.concatenate([first, out], axis=2)
