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


def _d2h(k: npt.NDArray) -> npt.NDArray:
    """h''(k) = 1/k - polygamma(1, k), below 0, with its digits for large k."""
    from scipy.special import polygamma

    big = k >= 20
    kb = np.where(big, k, 20.0)
    series = -(
        1 / (2 * kb**2) + 1 / (6 * kb**3) - 1 / (30 * kb**5) + 1 / (42 * kb**7)
    )
    ks = np.where(big, 1.0, k)
    return np.where(big, series, 1 / ks - polygamma(1, ks))


def _tilted(y: npt.NDArray, w: npt.NDArray, beta: npt.NDArray) -> tuple:
    """The mean and the variance of y under w e^{beta y}, for each beta:
    D'(beta) and D''(beta)."""
    t = np.multiply.outer(beta, y)
    q = w * np.exp(t - t.max(1)[:, None])
    q = q / q.sum(1)[:, None]
    mean = (q * y).sum(1)
    return mean, (q * (y - mean[:, None]) ** 2).sum(1)


#: The terms of the series of e^(beta y) that :func:`_moments` uses where
#: ``beta |y| <= 1``. What is left out is at most ``e (beta Y)^26 / 26!``
#: (``Y = max|y|``), and the sum is at least ``beta^2 / 3`` (``phi(t) >=
#: t^2 / 3`` for ``|t| <= 1``): at most ``3 e Y^2 / 26!`` of it, below 1e-20
#: for ``Y^2`` up to 1e6, which a standardised ``y`` reaches only with a
#: million rows.
_TERMS = 26


def _power_moments(y: npt.NDArray, w: npt.NDArray) -> npt.NDArray:
    """``sum w y^j / j!`` for ``j`` from 0 to ``_TERMS + 2``: with them
    ``sum w y^m e^(beta y)`` is ``sum_j beta^j M_(j+m) (j+m)!/j!``, a sum of
    ``_TERMS`` numbers in place of one over every row."""
    j = np.arange(_TERMS + 3)
    powers = y[None, :] ** j[:, None] / np.exp(gammaln(j + 1))[:, None]
    return (powers * w).sum(1)


def _moments(
    y: npt.NDArray,
    w: npt.NDArray,
    beta: npt.NDArray,
    series: npt.NDArray | None = None,
) -> tuple:
    """``D``, ``D'`` and ``D''`` at each beta, and how many of the betas
    read every row.

    Where ``beta max|y| <= 1`` and ``series`` (:func:`_power_moments` of
    ``y``) is given, by the series of e^(beta y). Its terms from ``beta^2 /
    2`` on fall by ``beta max|y|`` and more each, so ``D`` keeps its digits
    (a few eps relative), and the rest after ``_TERMS`` is below 1e-20 of
    it. Elsewhere from one pass over the ages: where ``beta y`` stays below 1
    by the series of :func:`_phi`, else as :func:`_D` and :func:`_tilted`
    do."""
    D = np.empty(len(beta))
    mean = np.empty(len(beta))
    var = np.empty(len(beta))
    near = np.zeros(len(beta), dtype=bool)
    if series is not None:
        near = beta * float(np.max(np.abs(y))) <= 1
    if series is not None and near.any():
        b = beta[near]
        j = np.arange(_TERMS)
        bj = b[:, None] ** j[None, :]
        # sum w phi(b y), sum w y e^(b y) and sum w y^2 e^(b y)
        less1 = (bj[:, 2:] * series[2:_TERMS]).sum(1)
        S1 = (bj * ((j + 1) * series[1 : _TERMS + 1])).sum(1)
        S2 = (bj * ((j + 1) * (j + 2) * series[2 : _TERMS + 2])).sum(1)
        D[near] = np.log1p(less1)
        mean[near] = S1 / (1 + less1)
        var[near] = S2 / (1 + less1) - mean[near] ** 2
    rest = ~near
    if rest.any():
        t = np.multiply.outer(beta[rest], y)
        top = t.max(1)
        small = top < _SUMMED
        Dr = np.empty(len(top))
        mr = np.empty(len(top))
        vr = np.empty(len(top))
        if small.any():
            ts = t[small]
            e = np.exp(ts)
            Dr[small] = np.log1p((_phi(ts) * w).sum(1))
            q = w * e
            q = q / q.sum(1)[:, None]
            mr[small] = (q * y).sum(1)
            vr[small] = (q * (y - mr[small][:, None]) ** 2).sum(1)
        big = ~small
        if big.any():
            tb = t[big]
            e = w * np.exp(tb - top[big][:, None])
            total = e.sum(1)
            Dr[big] = top[big] + np.log(total)
            q = e / total[:, None]
            mr[big] = (q * y).sum(1)
            vr[big] = (q * (y - mr[big][:, None]) ** 2).sum(1)
        D[rest], mean[rest], var[rest] = Dr, mr, vr
    return D, mean, var, int(rest.sum())


#: The relative rounding allowed for ``D'``, ``D''`` and the ends of the
#: bracket of the best shape (whose root moves with ``D``'s own rounding,
#: ``_D_ROUND``, by about as much), in the bounds of :func:`gap`
_SLACK = 1e-12


class _Edges:
    """What a cell needs of each of its ends (and of its middle, which
    becomes an end when it is split), worked out once."""

    def __init__(
        self,
        y: npt.NDArray,
        w: npt.NDArray,
        beta: npt.NDArray,
        series: npt.NDArray | None = None,
    ):
        self.beta = beta
        D, self.slope, var, self.rows = _moments(y, w, beta, series)
        self.var_low = var * (1 - _SLACK)
        self.D_low = D * (1 - _D_ROUND)
        # H above, as _H_above, and its bracket's lower end, from one search
        k1, k2 = _bracket(self.D_low)
        self.H_up = (
            _h(k1)
            - k1 * self.D_low
            + np.maximum(_dh(k1) - self.D_low, 0) * (k2 - k1)
        )
        # The best shape at beta is between these (D rounded either way)
        self.k_least = k1 * (1 - _SLACK)
        self.k_most = k2 * (1 + _SLACK)
        # A member at the same shape (any shape is one), all but the best
        self.member = np.log(beta) + _h(k1) - k1 * D

    def take(self, i: npt.NDArray) -> dict:
        return {
            name: getattr(self, name)[i]
            for name in vars(self)
            if name != "rows"
        }


def _fit_value(
    logs: npt.NDArray,
    w: npt.NDArray,
    least: float,
    spread: float,
    params: tuple[float, float, float],
) -> tuple[float, float]:
    """The log-likelihood a unit of the member ``params`` = ``(mu, sigma,
    Q)`` on the standardised log ages (whose spread is ``spread``; ``logs``
    are ``log1p((x - least) / least)``, ``w`` the shares), and a bound on its
    rounding.

    Its standardised log ages ``(log x - mu) / sigma`` are ``(log(least) -
    mu + logs) / sigma``. For ages close together for their size ``sigma``
    is small (1e-9 at Unix times), and the rounding of ``log(least)``, 2 ulp,
    is divided by it: 7e-6 there. It is the same in every row, a shift of
    the fit along ``mu``, so it enters through the fit's slope in that
    direction, which is about 0 at a fit, and through the curvature: the
    bound is ``|slope| E + curvature E^2 / 2``, with each row's own
    rounding beside it."""
    mu, sigma, Q = (float(v) for v in params)
    if not (np.isfinite(mu) and np.isfinite(Q) and 0 < sigma < np.inf):
        return -np.inf, np.inf
    eps = float(np.finfo(float).eps)
    log_least = float(np.log(least))
    a = log_least - mu
    d = a + logs
    u = d / sigma
    common = (2 * eps * abs(log_least) + eps * abs(a)) / sigma
    own = (2 * eps * np.abs(logs) + eps * np.abs(d)) / sigma + eps * np.abs(u)
    shift = common + float(own.max())
    with np.errstate(over="ignore", invalid="ignore"):
        if Q == 0:
            terms = 0.5 * u * u
            slope = u
            head = -0.5 * float(np.log(2 * np.pi))
            curve = 1.0
            own_h = 0.0
        else:
            k = 1 / Q**2
            t = Q * u
            terms = k * _phi(t)
            slope = np.expm1(t) / Q
            head = float(np.log(abs(Q)) + _h(np.array([k]))[0])
            if k < 20:
                # (h by k log k - k - log Gamma(k): a few eps of each)
                own_h = 8 * eps * (k * abs(np.log(k)) + k + abs(gammaln(k)))
            else:
                own_h = 0.0
            curve = float(np.sum(w * np.exp(t))) * np.exp(abs(Q) * shift)
        scale = float(np.log(spread / sigma))
        value = scale + head - float(np.sum(w * terms))
        error = (
            abs(float(np.sum(w * slope))) * common
            + float(np.sum(w * np.abs(slope) * own))
            + 0.5 * curve * shift**2
            # (the sums and the logs: a few eps of the sizes, per halving)
            + 4
            * eps
            * (abs(scale) + abs(head) + float(np.sum(w * np.abs(terms))))
            * np.log2(len(u) + 2)
            + own_h
        )
    if not (np.isfinite(value) and np.isfinite(error)):
        return -np.inf, np.inf
    return value, float(error)


#: The most profile points times rows that :func:`gap` works through, a
#: count and not seconds, so that the same data get the same label on every
#: machine: under a second (about 4e-8 s a row and point). Next to the
#: Normal the cells are of the first order (the README, section 2b, open
#: point 1): on LogNormal ages a ceiling took 30 s at 100,000 rows and did
#: not close. There, and with many rows, the proof stops early and the fit
#: is "not proven", as without it.
_WORK = 2e7


def gap(
    x: npt.ArrayLike,
    n: npt.ArrayLike | None,
    params: tuple[float, float, float],
    within: float,
    cells: int = 4096,
    memo: dict | None = None,
) -> float | None:
    """How far below the highest likelihood over every parameter value the
    GeneralizedGamma ``params`` = ``(mu, sigma, Q)`` is at most, on failures
    at the ages ``x`` (``n`` of each): a number no more than ``within``, with
    the fit above the limit ``B`` and so a maximum (the README, section 1);
    or ``None`` where that isn't shown within ``cells`` profile points, and
    ``_WORK`` points times rows (a point next to the Normal, by the series
    of :func:`_moments`, reads no row). In ``memo`` (one fit's,
    ``fitters.mle``) it
    keeps the highest target for these ages on which it ran out of work, and
    does not try again for a fit no higher: with a lower target every cell
    is harder to drop, so in practice it would run out again (not a
    theorem: the first cells move with the target; of 1,440 that ran out in
    the second reading, no lower fit was then proven). Withholding a proof
    is safe either way. A higher fit, from another start, is tried: the
    label does not depend on the order of the starts.

    The ceiling of :func:`decide`, aimed at the fit plus ``within``, with a
    second-order bound on each cell as well: on ``[b1, b2]``, the profile's
    ``p'' = -1/beta^2 + D'^2 / |h''(k)| - k D''`` is at most
    ``-1/b2^2 + max D'^2 / |h''(k(b1))| - k(b2) D''(b1) e^{-(b2 - b1) R}``.
    ``D'`` rises with beta, the best shape ``k`` falls (so is at most
    ``k(b1)`` and at least ``k(b2)``), ``|h''|`` falls with ``k``, and a tilt
    changes the variance by at most that factor. Each is taken at the end of
    its bracket and rounding that makes the bound higher (``_SLACK``, and
    ``D'`` to the rounding of the weighted mean of the ages, which ``k D'``
    multiplies by ``1/beta^2`` next to the Normal). So the cells next to the
    peak can be wide. Next to the Normal (beta near 0) the second-order
    bound is a difference of terms of ``1/beta^2``, and of the first order
    in effect: the cells there are many, and cheap.
    """
    x = np.asarray(x, dtype=float)
    w = np.ones(len(x)) if n is None else np.asarray(n, dtype=float)
    keep = w > 0
    x, w = x[keep], w[keep]
    # (by the ages and counts: the ceiling is of a fit with nothing held)
    key = ("gap", x.tobytes(), w.tobytes())
    cells = min(cells, int(_WORK / len(x)))
    units = float(w.sum())
    # Rounding a unit is about 1e-14 (the second reading): a tenth of the
    # tolerance a unit has to stay well above it
    margin = min(MARGIN, 0.1 * within / units)
    if margin < 1e-13:
        return None
    least = float(x.min())
    logs = np.log1p((x - least) / least)
    w = w / units
    y = logs - float(np.sum(w * logs))
    spread = float(np.sqrt(np.sum(w * y * y)))
    y = y / spread
    # The fit a unit on the standardised log ages, at most its rounding high
    fit, error = _fit_value(logs, w, least, spread, params)
    fit -= error
    target = fit + within / units
    reach = float(np.ptp(y))
    limit = float(-np.log(min(y.max(), -y.min())) - 1)
    normal = float(-0.5 * np.log(2 * np.pi) - 0.5)
    # (above the limit, the fit shows that there is a maximum)
    if not (limit < fit - margin and normal < target - margin):
        return None
    if memo is not None and memo.get(key, -np.inf) >= target:
        return None  # (it ran out of work on a fit as high)
    # Next to beta = 0: the Normal's value plus beta R / 2
    start = 2 * (target - margin - normal) / max(reach, 1e-300)
    highest = max(limit, normal + start * reach / 2)
    used = 0
    work = 0.0
    eps = float(np.finfo(float).eps)
    for v in (y, -y):
        up = float(v.max())
        share = float(w[v == up].sum())
        last = (np.log(1 / share) + _EULER + 1.7811 / share) / up
        last = last * (1 + 1e-12) + 1e-9
        if not start < last:
            continue
        series = _power_moments(v, w)
        # D' is the tilted mean less the weighted mean, which is 0 only to
        # its rounding: next to the Normal k D' is 1/beta^2 times it
        # (and the tilted mean has its own rounding: a pairwise sum of n
        # terms, each at most max|v|)
        rounding = (2 * np.log2(len(v)) + 16) * eps * float(np.max(np.abs(v)))
        off = abs(float(np.sum(w * v))) + rounding
        ends = _Edges(v, w, np.geomspace(start, last, 17), series)
        work += ends.rows * len(v)
        lo, hi = ends.take(np.arange(16)), ends.take(np.arange(1, 17))
        while len(lo["beta"]):
            used += len(lo["beta"])
            if used > cells or work > _WORK:
                if memo is not None:
                    memo[key] = max(memo.get(key, -np.inf), target)
                return None
            mid = _Edges(v, w, np.sqrt(lo["beta"] * hi["beta"]), series)
            work += mid.rows * len(v)
            if np.any(mid.member > target + margin):
                return None  # (a member above the fit: not the maximum)
            with np.errstate(divide="ignore", invalid="ignore"):
                first = np.log(hi["beta"]) + lo["H_up"]
                # p'' = -1/beta^2 + D'^2 / |h''(k)| - k D'' on the cell: D'
                # rises with beta, the best shape k falls, |h''| falls with
                # k (so at lo's largest shape), and D'' is at least its
                # value at lo times e^{-(hi - lo) R}
                most = (
                    np.maximum(np.abs(lo["slope"]), np.abs(hi["slope"])) + off
                ) ** 2
                curve = (
                    -1 / hi["beta"] ** 2
                    + most / (-_d2h(lo["k_most"]) * (1 - _SLACK))
                    - hi["k_least"]
                    * lo["var_low"]
                    * np.exp(-(hi["beta"] - lo["beta"]) * reach)
                )
                # |p'(mid)| = |1/mid - k D'(mid)| at most, for any k in the
                # bracket and D' to its rounding
                m, k1, k2 = mid.beta, mid.k_least, mid.k_most
                p1 = (
                    np.maximum(
                        np.abs(1 / m - k1 * mid.slope),
                        np.abs(1 / m - k2 * mid.slope),
                    )
                    + k2 * off
                    + 4 * eps * (1 / m + k2 * np.abs(mid.slope))
                )
                half = np.maximum(hi["beta"] - m, m - lo["beta"])
                rise = p1 * half
                # the highest a parabola with that curvature can be
                inside = np.where(
                    curve < 0,
                    np.minimum(p1**2 / (2 * -curve), rise),
                    rise + 0.5 * curve * half**2,
                )
                second = np.log(m) + mid.H_up + inside
            ceiling = np.minimum(first, second)
            # (a cell whose ceiling is nan is kept: it proves nothing)
            keep = ~(ceiling < target - margin)
            highest = max(
                highest, float(np.max(ceiling[~keep], initial=-np.inf))
            )
            middle = mid.take(np.flatnonzero(keep))
            lo, hi = (
                {name: np.r_[lo[name][keep], middle[name]] for name in lo},
                {name: np.r_[middle[name], hi[name][keep]] for name in hi},
            )
    return max(0.0, (highest - fit) * units)
