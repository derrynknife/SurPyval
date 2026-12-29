r"""The power law cut off above, ``F(y) = e^{rate (y - cut)}`` on the log age
up to ``cut``, that a GeneralizedGamma (``Q`` growing without bound) and an
ExpoWeibull (``mu`` falling to 0) both tend to: what no such law is above, and
the small shapes at which no member is above the best of them.

``rows`` are those of ``_shape_profile``. For the Pareto law from a cut on, the
other limit of the GeneralizedGamma, give the reversed ones."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from ._shape_profile import Rows


class Small(NamedTuple):
    """What a family's small shapes ``k`` are bounded by: on the scale ``u``
    on which its density tends to ``e^u``, ``u < 0``, the density is at most
    ``e^{u + gamma k - e^{u/k} / part}``, and its mass past 0 at most ``mass
    k e^{gamma k}``, for ``0 < k <= 1``."""

    gamma: float
    part: float
    mass: float


#: ``u - e^{u/k} - log Gamma(1 + k)``, and ``-log Gamma(1 + k) <= gamma k``
#: (Euler's); ``int_1^inf t^(k - 1) e^-t dt <= 1/e``
GENERALIZED_GAMMA = Small(0.5772156649015329, 1.0, float(np.exp(-1)))
#: ``(1 - e^-v)^(mu - 1) v e^-v`` with ``v = e^{u/mu}``, and ``1 - e^-v >= v
#: e^{-v/2}``: at most ``v^mu e^{-(1 + mu) v / 2}``
EXPO_WEIBULL = Small(0.0, 2.0, 2 * float(np.exp(-0.5)))


class Cut(NamedTuple):
    """The best power law cut off above: ``F(y) = e^{rate (y - cut)}``."""

    #: Its log-likelihood on the scaled log ages, and what none of these
    #: laws is above (:func:`_most`)
    value: float
    high: float
    #: The shape below which every member is below it; 0 where
    #: that isn't proven
    settled: float
    #: Where it is, and ``A / n_T`` (:func:`_settled`); 0 where no
    #: failure is at the cut
    cut: float
    rate: float
    share: float


def cut_off(rows: Rows, small: Small) -> Cut | None:
    """The law of :class:`Cut` on ``rows``; ``None`` where there is no best
    one."""
    from .distributions._cut_off_laws import CutRows, from_a_cut

    none = np.full(len(rows.r), np.inf)
    start = np.r_[rows.r, np.full(len(rows.l), -np.inf), rows.s]
    end = np.r_[none, rows.l, rows.e]
    n = np.r_[rows.n_r, rows.n_l, rows.n_i]
    found = from_a_cut(CutRows(-rows.x, rows.n_x, -end, -start, n))
    if found is None:
        return None
    value, cut, rate = found
    cut = -cut
    ages = np.r_[rows.x, end[np.isfinite(end)]]
    nearest = float(ages[np.argmin(np.abs(ages - cut))])
    high = min(
        _most(rows, start, end, n, c, rate * (1 + more))
        for c in {cut, nearest}
        for more in (1e-9, 1e-7, 1e-6, 1e-5)
    )
    # (where to start from at a small shape: :func:`_near_the_cut`)
    failures = float(np.sum(rows.n_x[rows.x == cut]))
    share = 0.0
    if failures:
        inside = (end >= cut) & (start < cut)
        e = np.exp(rate * (start[inside] - cut))
        share = float(np.sum(rows.n_x) + np.sum(n[end < cut]))
        share = (share - float(np.sum(n[inside] * e / (1 - e)))) / failures
    return Cut(
        value,
        high,
        _settled(small, rows, start, end, n, cut, rate),
        cut,
        rate,
        max(share, 0.0),
    )


def _most(
    rows: Rows,
    start: npt.NDArray,
    end: npt.NDArray,
    n: npt.NDArray,
    cut: float,
    rate: float,
) -> float:
    """What no law cut off above is above, from the slopes of the one with
    ``cut`` and ``rate`` (weak duality: :func:`_settled`, at ``k = 0``).
    They may be any that add up to 0 with a sum of slopes times ages of at
    most 0. What is missing from a sum of 0 goes to the rows with an end at
    the cut: a failure there may have any slope up to 1, and the end of a
    range any from 0 to the slope that it has just past the cut, ``1 + t``.
    Where there are none, the ``t`` are taken in the same ratio."""
    if not np.all(start < cut):
        return np.inf
    at = rows.x >= cut
    holds = (end >= cut) & np.isfinite(start)
    before = end < cut
    between = before & np.isfinite(start)
    e = np.exp(rate * np.where(holds, start - cut, 0.0))
    t = np.where(holds, e / np.where(holds, 1 - e, 1.0), 0.0)
    missing = float(np.sum(n * t))
    missing -= float(rows.n_x[~at].sum() + n[before].sum())
    failures_at = float(rows.n_x[at].sum())
    ends_at = float(np.sum((n * (1 + t))[end == cut]))
    if missing > ends_at + failures_at or (missing < 0 and not failures_at):
        if not missing > 0 or failures_at or ends_at:
            if not np.sum(n * t) > 0:
                return np.inf
        t = t * (1 - missing / float(np.sum(n * t)))
    span = np.where(between, end, 0.0) - np.where(between, start, 0.0)
    e = np.exp(-rate * span)
    t = np.where(between, e / np.where(between, 1 - e, 1.0), t)
    # The slopes times the ages past the cut (0 for what is at it)
    total = float(np.sum((rows.n_x * (rows.x - cut))[~at]))
    total += float(np.sum(n[before] * (end[before] - cut)))
    total += float(np.sum(n * t * span))
    total -= float(np.sum((n * t)[holds] * (start[holds] - cut)))
    safe = np.where(t > 0, t, 1.0)
    own = np.where(t > 0, t * np.log(safe / (1 + safe)) - np.log1p(t), 0.0)
    high = float(np.sum(n * own))
    failures = float(rows.n_x.sum())
    if not total < 0:
        return np.inf
    if failures:
        high += failures * (float(np.log(failures / -total)) - 1)
    return high + 1e-12 * (rows.units + abs(high))


def _settled(
    small: Small,
    rows: Rows,
    start: npt.NDArray,
    end: npt.NDArray,
    n: npt.NDArray,
    cut: float,
    rate: float,
) -> float:
    r"""A shape ``k_0`` such that every member with ``0 < k < k_0`` is below
    the best power law cut off above, or 0 where none is proven.

    It is for the law that is cut at the last failure ``y_T``, with every
    other range beginning before it. Write ``v = rate (y - y_T)``, ``A = n_T
    (1 - \lambda_T)`` below, and take the multipliers of the law's own best
    rate: a slope for each end of each row, ``n`` of them adding up to 0:

    - 1 for a failure before ``y_T`` and for one found failed before it;
    - ``-t``, ``t = e^v / (1 - e^v)``, at the start of a range that ``y_T`` is
      in, ``v`` that of the start;
    - for an interval before ``y_T``, ``-t`` and ``1 + t``, with ``v`` the
      difference of its ends';
    - ``\lambda_T`` for each of the ``n_T`` failures at ``y_T``, whatever
      makes the sum 0. Where no range ends at ``y_T``, ``\lambda_T <= 1``
      says that the cut is the best one. Where one does it can be above 1.
      Nothing is proven unless it is below 1 (``A > 0``).

    As the slopes add up to 0, a member ``u = rho y - a`` of shape ``k`` has a
    log-likelihood of at most the sum over the rows of the highest value of
    the row's term less its slopes times ``u``, and a term that depends on
    ``rho`` and the slopes only: weak duality, with equality at ``k = 0`` for
    the law. With ``g``, ``b`` and ``M`` the three numbers of ``small``, a
    row's term is higher than there by at most:

    - ``g k`` for a failure before ``y_T``;
    - that and ``k h (log(b k h) - 1)``, ``h = 1 - \lambda_T``, for one at it
      (the highest of ``h u - e^{u/k} / b``);
    - that and ``(1 + t) M k`` for any other row, where ``b k t <= 1`` and ``M
      k <= e^s``, ``s = t log t - (1 + t) log(1 + t)`` its value at 0. The
      row's chance is at most ``e^{g k}`` times ``1 + M k - e^v`` where
      ``y_T`` is in the range and its start ``v < 0``, whose highest log less
      ``-t v`` is ``s + (1 + t) log(1 + M k)``. A start past 0 leaves at most
      ``M k``, which falls with it at a rate of at least ``1 / (b k) >= t``
      (the density at 0 over the mass past it, and a log-concave density's
      tail falls ever faster).

    So with ``C`` the sum of the ``g`` and the ``(1 + t) M``, a member is above
    the law by at most ``k (A log(b k A / n_T) - A + C)``, below 0 for ``k <
    (n_T / (b A)) e^{1 - C / A}``.

    The slopes used are those of the exact best rate. It lies within one part
    in ``10^7`` of the one found (its slope changes sign there: checked), and
    the answer is taken at both ends, less one part in a hundred."""
    if not len(rows.x) or not cut <= rows.x.max():
        return 0.0
    y_t = float(rows.x.max())
    if not np.all(start < y_t):
        return 0.0
    at = rows.x == y_t
    n_t = float(rows.n_x[at].sum())
    holds = np.where(end >= y_t, np.isfinite(start), False)
    certain = (end >= y_t) & np.isneginf(start)
    between = (end < y_t) & np.isfinite(start)
    gap = np.zeros(len(start))
    gap[holds] = start[holds] - y_t
    gap[between] = start[between] - end[between]
    has_t = holds | between
    before = end < y_t
    units = float(rows.n_x.sum() + n[~certain].sum())
    spare = float(np.sum(rows.n_x * (rows.x - y_t)))
    spare += float(np.sum(n[before] * (end[before] - y_t)))
    out = np.inf
    signs = []
    for r in (rate * (1 - 1e-7), rate * (1 + 1e-7)):
        e = np.exp(r * gap[has_t])
        t = np.zeros(len(start))
        t[has_t] = e / (1 - e)
        signs.append(
            float(rows.n_x.sum()) / r + spare - float(np.sum(n * t * gap))
        )
        A = n_t + float(rows.n_x[~at].sum() + n[before].sum())
        A -= float(np.sum((n * t)[holds]))
        if not A > 1e-3 * units:
            return 0.0
        C = small.gamma * units
        C += small.mass * float(np.sum((n * (1 + t))[~certain]))
        s = t[has_t] * np.log(t[has_t] / (1 + t[has_t])) - np.log1p(t[has_t])
        out = min(
            out,
            n_t / (small.part * A) * float(np.exp(1 - C / A)),
            1.0,
            float(np.min(1 / (small.part * t[has_t]), initial=1.0)),
            float(np.min(np.exp(s) / small.mass, initial=1.0)),
        )
    if not (np.isfinite(out) and signs[0] > 0 > signs[1]):
        return 0.0
    return 0.99 * out
