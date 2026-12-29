r"""The laws cut off at one end that a GeneralizedGamma tends to as ``Q`` runs
off with :math:`\sigma Q` held, fitted to data.

On the log ``v`` of the age, as ``Q`` falls to :math:`-\infty`, its survival
function tends to :math:`e^{-A (v - c)}` from a cut ``c`` on, :math:`A = 1 /
(\sigma |Q|)`: a Pareto law of the age. As ``Q`` grows, its distribution
function tends to the mirror image, :math:`e^{A (v - c)}` up to ``c``: a power
law. No member is either of them, but members come as near them as any, in
likelihood too. With an offset that runs to :math:`-\infty` they are laws of
the age itself: an exponential one from ``c`` on, or its mirror image.

With the cut at or below every exact failure, the log-likelihood of rows
without windows is concave in ``A`` and ``A c`` together: each row's is the log
of a probability of a law with a log-concave density, or of that density, and
the row's ends are linear in the two. So for a given cut the best rate is
where one falling function is 0, and along the cuts, the best rate for each,
there is one peak.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import brentq, minimize_scalar


class CutOffLaw(NamedTuple):
    """The best law cut off at one end: its log-likelihood on the data, its
    ``cut`` and ``rate`` (``A``), and the ``side`` of the cut it lies on: 1
    for the law from the cut on, -1 for the one up to it."""

    log_likelihood: float
    side: int
    cut: float
    rate: float


class CutRows(NamedTuple):
    """The failures at a known value, and the ranges of the other units, with
    their counts."""

    failed: npt.NDArray
    n_failed: npt.NDArray
    start: npt.NDArray
    end: npt.NDArray
    n: npt.NDArray

    def mirrored(self) -> CutRows:
        return CutRows(
            -self.failed, self.n_failed, -self.end, -self.start, self.n
        )


def best_cut_off_law(
    data: Any, logs: bool, sides: tuple[int, ...] = (1, -1)
) -> CutOffLaw | None:
    """The better of the two laws (or the one of ``sides``) on ``data`` (a
    ``SurpyvalData``), on the logs of the ages with ``logs``; ``None`` for
    truncated data, whose likelihood is not concave, and where neither has a
    best rate."""
    low = 0.0 if logs else -np.inf
    if np.any(np.asarray(data.tl) > low) or np.any(
        np.asarray(data.tr) < np.inf
    ):
        return None

    def v(values: Any) -> npt.NDArray:
        values = np.asarray(values, dtype=float)
        with np.errstate(divide="ignore"):
            return np.log(np.maximum(values, 0.0)) if logs else values

    rows = CutRows(
        v(data.x_o),
        np.asarray(data.n_o, dtype=float),
        np.concatenate(
            [v(data.x_r), np.full(len(data.x_l), -np.inf), v(data.x_il)]
        ),
        np.concatenate(
            [np.full(len(data.x_r), np.inf), v(data.x_l), v(data.x_ir)]
        ),
        np.concatenate([data.n_r, data.n_l, data.n_i]).astype(float),
    )
    found = []
    for side in sides:
        best = from_a_cut(rows if side > 0 else rows.mirrored())
        if best is not None:
            value, cut, rate = best
            found.append(CutOffLaw(value, side, side * cut, rate))
    if not found:
        return None
    best_law = max(found)
    # (the density of an age, not of its log)
    jacobian = float(np.sum(rows.n_failed * rows.failed)) if logs else 0.0
    return best_law._replace(log_likelihood=best_law.log_likelihood - jacobian)


def from_a_cut(rows: CutRows) -> tuple[float, float, float] | None:
    """``(log-likelihood, cut, rate)`` of the best law from a cut on."""
    bounded = np.isfinite(rows.end)
    # A failure is not before the cut, and one by some age is after it
    top = float(
        min(
            np.min(rows.failed, initial=np.inf),
            np.min(rows.end[bounded], initial=np.inf),
        )
    )
    if not np.isfinite(top):
        return None
    if not bounded.any():
        # The likelihood rises with the cut, up to the first failure
        return _best_rate(rows, top)
    seen = np.concatenate([rows.failed, rows.start, rows.end])
    seen = seen[np.isfinite(seen)]
    wide = float(np.ptp(seen))
    last = max(
        np.max(rows.failed, initial=-np.inf),
        np.max(rows.start, initial=-np.inf),
    )
    if not last > top:
        # One value explains every row, and the rate has no end
        return None

    def value(q: float) -> float:
        best = _best_rate(rows, top - wide * float(np.exp(q)))
        return -np.inf if best is None else best[0]

    # (far out, a law with the same chance of failure at every age: rows that
    # are all left or right censored can ask for it)
    grid = np.linspace(-20.0, 16.0, 37)
    values = [value(q) for q in grid]
    k = int(np.argmax(values))
    if not np.isfinite(values[k]):
        return None
    # (one peak, so it is next to the best of the grid)
    peak = minimize_scalar(
        lambda q: -value(q),
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-7},
    )
    q = float(peak.x) if -peak.fun > values[k] else float(grid[k])
    found = [_best_rate(rows, top - wide * float(np.exp(q)))]
    if np.any(rows.failed == top):
        found.append(_best_rate(rows, top))
    return max((f for f in found if f is not None), default=None)


def _best_rate(rows: CutRows, cut: float) -> tuple[float, float, float] | None:
    """``(log-likelihood, cut, rate)`` at the best rate for ``cut``, or
    ``None`` where there is none."""
    bounded = np.isfinite(rows.end)
    failures = float(np.sum(rows.n_failed))
    # The time each unit is known to have lived past the cut
    lived = np.maximum(rows.start - cut, 0.0)
    total = float(np.sum(rows.n_failed * (rows.failed - cut)))
    total += float(np.sum(rows.n * lived))
    n = rows.n[bounded]
    width = rows.end[bounded] - cut - lived[bounded]
    if not total > 0 or not np.all(width > 0):
        return None

    def slope(q: float) -> float:
        # That of the log-likelihood in the rate, times the rate
        A = float(np.exp(q))
        t = np.minimum(A * width, 700.0)
        return failures + float(np.sum(n * t / np.expm1(t))) - A * total

    if len(n):
        # (each bounded row's term is between 0 and 1)
        high = float(np.log((failures + np.sum(n)) / total))
        if not np.isfinite(slope(high)):
            # (a row of a weight next to the largest double)
            return None
        low = high - 1.0
        while not slope(low) > 0:
            low -= 2.0
            if low < high - 80.0:
                return None
        A = float(np.exp(brentq(slope, low, high + 1e-9, xtol=1e-10)))
    else:
        A = failures / total
    value = -A * total + float(np.sum(n * np.log(-np.expm1(-A * width))))
    if failures:
        value += failures * float(np.log(A))
    return value, cut, A
