r"""Whether a GeneralizedGamma has a maximum likelihood on failures at known
ages (complete data, no truncation), proven for every parameter value.

On the log ages ``y``, standardised to mean 0 and variance 1 (both weighted),
write the member with ``Q > 0`` as ``z = beta y - c`` with ``e^z`` a
Gamma(``k``) variable. Setting the slopes in ``c`` and ``k`` to 0, the
highest log-likelihood a unit at a given ``beta`` is

.. math::
    p(\beta) = \log\beta + H(D(\beta)), \quad
    D(\beta) = \log \overline{e^{\beta y}}, \quad
    H(D) = \max_k \; h(k) - k D, \quad h(k) = k \log k - k - \log\Gamma(k),

and any ``k`` gives a member with ``log beta + h(k) - k D(beta)``. The
members with ``Q < 0`` are the same for ``-y``, and the Normal (``Q = 0``)
is the limit ``beta -> 0``. As ``k`` falls to 0 the family tends to a power
law cut off at the last failure, or (for ``-y``) a Pareto law from the first,
and nothing else that isn't a member, so

.. math::
    B = -\log \min(\max y, -\min y) - 1

a unit is the most that the likelihood can be brought near without a
member. There is a maximum exactly when some member reaches ``B``.

- **Yes**: an actual member is above ``B`` (by :data:`MARGIN` a unit).
- **No**: every member is below it. ``D`` rises with ``beta`` and ``H``
  falls with ``D``, so on ``[b1, b2]`` no member is above
  ``log b2 + H(D(b1))``; near ``beta = 0`` none is above the Normal's value
  plus ``beta R / 2`` (``R`` the range of ``y``), as the tilted variance is
  at least ``e^{-beta R}``; and past ``beta_T`` none is above ``B``. The
  stretch up to ``beta_T`` is cut into cells until each is below ``B``.
- **Can't tell** (``None``): near a tie, where the cells would never end.

``h`` and ``h'`` come from Stirling's series for ``k >= 20``, ``D`` from
centred values with a series for ``e^t - 1 - t``, and ``H`` from a bracket
of the root of ``h'(k) = D``, which lies between ``1/(2D)`` and ``1/D``.
Every claim has to clear ``B`` by :data:`MARGIN` a unit, far above the
rounding of terms of size 50 or less.

The proof, and its checks in 50 digits, are on the research branch
(``research/best_answer/larger_families``, section 2): read once, then
repaired near ties after a second reading.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.special import digamma, gammaln

_EULER = 0.5772156649015329
#: What a claim has to clear ``B`` by, a unit
MARGIN = 1e-10
#: Relative rounding allowed for in ``D`` where it is bounded from below
_D_ROUND = 1e-13
#: The most cells kept at once before the answer is "can't tell"
_CELLS = 8192


class Decision(NamedTuple):
    """What the ages say."""

    #: ``True``, ``False``, or ``None`` (can't tell)
    exists: bool | None
    #: ``B`` and the best member found, a unit, on the standardised log ages
    limit: float
    best: float
    #: That member as SurPyval's ``(mu, sigma, Q)``; ``None`` for the Normal
    #: limit and where none was found
    member: tuple[float, float, float] | None = None


def _h(k: npt.NDArray) -> npt.NDArray:
    """k log k - k - log Gamma(k), with its digits for large k."""
    big = k >= 20
    kb = np.where(big, k, 20.0)
    series = (
        0.5 * np.log(kb / (2 * np.pi))
        - 1 / (12 * kb)
        + 1 / (360 * kb**3)
        - 1 / (1260 * kb**5)
        + 1 / (1680 * kb**7)
    )
    ks = np.where(big, 1.0, k)
    return np.where(big, series, ks * np.log(ks) - ks - gammaln(ks))


def _dh(k: npt.NDArray) -> npt.NDArray:
    """log k - digamma(k), with its digits for large k."""
    big = k >= 20
    kb = np.where(big, k, 20.0)
    series = (
        1 / (2 * kb)
        + 1 / (12 * kb**2)
        - 1 / (120 * kb**4)
        + 1 / (252 * kb**6)
        - 1 / (240 * kb**8)
    )
    ks = np.where(big, 1.0, k)
    return np.where(big, series, np.log(ks) - digamma(ks))


def _bracket(D: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """``[k1, k2]`` about the root of ``h'(k) = D``, with
    ``h'(k1) >= D >= h'(k2)`` as computed: ``1/(2k) < h'(k) < 1/k``."""
    lo, hi = np.log(0.5 / D), np.log(1 / D)
    # 32 halvings leave a bracket 2e-10 wide (relative), which moves H by
    # about h'' times its square: far below MARGIN
    for _ in range(32):
        mid = (lo + hi) / 2
        above = _dh(np.exp(mid)) >= D
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return np.exp(lo), np.exp(hi)


def _H_above(D: npt.NDArray) -> npt.NDArray:
    """At least H(D): h(k) - k D is concave in k, and its slope changes sign
    inside the bracket."""
    k1, k2 = _bracket(D)
    return _h(k1) - k1 * D + np.maximum(_dh(k1) - D, 0) * (k2 - k1)


def _member(D: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """``h(k) - k D`` at an actual shape ``k``, at most H(D), and that k."""
    k1, _ = _bracket(D)
    return _h(k1) - k1 * D, k1


def _phi(t: npt.NDArray) -> npt.NDArray:
    """e^t - 1 - t, with its digits for small t."""
    small = np.abs(t) < 0.1
    s = np.where(small, t, 0.0)
    series = s**2 * (
        1 / 2
        + s
        * (
            1 / 6
            + s
            * (
                1 / 24
                + s
                * (
                    1 / 120
                    + s
                    * (1 / 720 + s * (1 / 5040 + s * (1 / 40320 + s / 362880)))
                )
            )
        )
    )
    return np.where(small, series, np.expm1(t) - t)


#: Below this largest tilt ``D`` is ``log1p`` of a sum of ``e^t - 1 - t``,
#: terms of one sign that keep their digits (``e^500`` is far from
#: overflow); above it ``top + log(...)``, two numbers of size ``top``,
#: whose difference loses ``top / D`` of ``D``'s digits. With an age 150 sd
#: out (1e5 units and more) and ``top = 1`` that was 2e-11 of ``D``, above
#: ``_D_ROUND`` (the second reading of the "verified" branch).
_SUMMED = 500.0


def _D(y: npt.NDArray, w: npt.NDArray, beta: npt.NDArray) -> npt.NDArray:
    """log of the w-weighted mean of e^{beta y} (y centred), for each beta."""
    t = np.multiply.outer(beta, y)
    top = t.max(1)
    small = top < _SUMMED
    with np.errstate(over="ignore", invalid="ignore"):
        inside = np.log1p((_phi(np.where(small[:, None], t, 0.0)) * w).sum(1))
        outside = top + np.log((np.exp(t - top[:, None]) * w).sum(1))
    return np.where(small, inside, outside)


def decide(x: npt.ArrayLike, n: npt.ArrayLike | None = None) -> Decision:
    """Whether a GeneralizedGamma fitted by maximum likelihood to failures
    at the ages ``x`` (``n`` of each, which may be weights) has a maximum.
    A row of count or weight 0 stands for nobody and is left out (the
    youngest and oldest age are taken over the rest); the ages left must
    be above 0 and not all the same."""
    x = np.asarray(x, dtype=float)
    w = np.ones(len(x)) if n is None else np.asarray(n, dtype=float)
    keep = w > 0
    x, w = np.ascontiguousarray(x[keep]), np.ascontiguousarray(w[keep])
    return _decide(x.tobytes(), w.tobytes())


@lru_cache(maxsize=64)
def _decide(x_bytes: bytes, w_bytes: bytes) -> Decision:
    x = np.frombuffer(x_bytes)
    # The logs from the youngest age, each with its digits relative to its
    # own size: log(x) of ages close together for their size (Unix times)
    # loses them before any margin applies (the second reading)
    least = float(x.min())
    logs = np.log1p((x - least) / least)
    w = np.frombuffer(w_bytes)
    w = w / w.sum()
    centre = float(np.sum(w * logs))
    y = logs - centre
    spread = float(np.sqrt(np.sum(w * y * y)))
    y = y / spread
    reach = float(np.ptp(y))
    limit = float(-np.log(min(y.max(), -y.min())) - 1)
    normal = float(-0.5 * np.log(2 * np.pi) - 0.5)
    best = (normal, 0, 0.0, 0.0)

    def found(sign: int, v: npt.NDArray, beta: npt.NDArray) -> None:
        nonlocal best
        value, k = _member(_D(v, w, beta))
        p = np.log(beta) + value
        i = int(np.argmax(p))
        if p[i] > best[0]:
            best = (float(p[i]), sign, float(beta[i]), float(k[i]))

    def decision(exists: bool | None) -> Decision:
        return Decision(
            exists,
            limit,
            best[0],
            _as_params(best, y, w, centre, spread, least),
        )

    if best[0] > limit + MARGIN:
        # (the Normal is a member: most large samples end here)
        return decision(True)
    todo = []
    for sign, v in ((1, y), (-1, -y)):
        up = float(v.max())
        share = float(w[v == up].sum())
        # past this no member is above B (README, section 2)
        last = (np.log(1 / share) + _EULER + 1.7811 / share) / up
        grid = np.linspace(0.0, last * (1 + 1e-12) + 1e-9, 65)
        lo, hi = grid[:-1], grid[1:]
        found(sign, v, hi)
        todo.append((sign, v, lo, hi))
    while todo:
        if best[0] > limit + MARGIN:
            return decision(True)
        kept = []
        for sign, v, lo, hi in todo:
            near = normal + hi * reach / 2
            inner = lo > 0
            safe = np.where(inner, lo, 1.0)
            with np.errstate(divide="ignore", invalid="ignore"):
                low_D = _D(v, w, safe) * (1 - _D_ROUND)
                ceiling = np.log(hi) + _H_above(low_D)
            ceiling = np.where(inner, np.minimum(ceiling, near), near)
            # (a cell whose ceiling is nan is kept: it proves nothing)
            keep = ~(ceiling < limit - MARGIN)
            lo, hi = lo[keep], hi[keep]
            if not len(lo):
                continue
            if len(lo) > _CELLS:
                return decision(None)
            mid = (lo + hi) / 2
            found(sign, v, mid)
            kept.append((sign, v, np.r_[lo, mid], np.r_[mid, hi]))
        todo = kept
    return decision(False if best[0] < limit - MARGIN else None)


def _as_params(
    best: tuple,
    y: npt.NDArray,
    w: npt.NDArray,
    centre: float,
    spread: float,
    least: float,
) -> tuple[float, float, float] | None:
    """The member ``(sign, beta, k)`` on the standardised log ages as
    SurPyval's ``(mu, sigma, Q)``, with its best location (``centre`` is
    the mean of the logs less that of the youngest age, ``least``)."""
    _, sign, beta, k = best
    if not sign:
        return None
    # The best c makes the weighted mean of e^z equal to k
    c = float(_D(sign * y, w, np.array([beta]))[0]) - np.log(k)
    Q = sign / np.sqrt(k)
    sigma = abs(Q) * spread / beta
    # z = log k + Q (log x - mu) / sigma
    #   = sign beta (log x - centre) / spread - c
    mu = np.log(least) + centre + sign * (np.log(k) + c) * spread / beta
    return float(mu), float(sigma), float(Q)
