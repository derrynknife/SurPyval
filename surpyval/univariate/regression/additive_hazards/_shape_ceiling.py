r"""A ceiling for additive hazards with a Weibull baseline over every shape,
scale and coefficient there is (``docs/proofs/additive_weibull.rst``).

With ``xb`` the last time, ``y = log(x / xb)`` and ``t`` the baseline's
cumulative hazard at ``xb``, a unit has

.. math::
    H_i = t e^{s y_i} + x_i \beta'Z_i , \qquad
    h_i = t s e^{s y_i} / x_i + \beta'Z_i ,

both linear in ``(t, beta)`` at a fixed shape ``s``. So the log-likelihood is
concave in them there, and has a ceiling from multipliers (theorem 1): numbers
``q > 0``, one for each limit ``h_i >= 0`` and ``H_i >= 0``, that balance its
slopes. The ceiling is a function of ``s`` alone. Over a range of shapes the
multipliers are moved with ``s`` so that they balance all along (theorem 2).
Shapes above ``S`` have a formula (theorem 3), and those next to 0 one set of
multipliers (theorem 4). All in ranges
(:mod:`surpyval.utils.enclosures`).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.optimize import linprog

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.utils import enclosures as en
from surpyval.utils.box_proof import evaluate
from surpyval.utils.enclosures import Iv, trusted
from surpyval.utils.linalg import finite_pinv
from surpyval.utils.weights import as_weighted

from ..kinds import ADDITIVE_HAZARD

Array = npt.NDArray

#: What the multipliers of the limits cost, in all, in log-likelihood
_COST = 1e-7
#: Ranges of shapes looked at before giving up
RANGES = 20_000
_AT_ONCE = 64
#: Added to ``e^{s y}`` in the limits at large shapes (:func:`_slopes`)
_FLOOR = 1e-8
_NOT_TRUSTED = (
    "numpy's exp or log is less exact on this machine than a proof needs"
)
_LARGEST = Fraction(float(np.finfo(float).max))
#: The width, as a share, at which a range is tried without it
_NARROW = 1e-2


class Rows(NamedTuple):
    """Units watched from 0 to ``x``: failed there, or still running."""

    x: Array
    failed: Array
    n: Array
    Z: Array

    @property
    def y(self) -> Iv:
        return en.log(en.constant(self.x)) - en.log(
            en.constant(np.max(self.x))
        )


class Ceiling(NamedTuple):
    """What :func:`ceiling` found."""

    #: Nothing is more than this above the level; ``None`` if not shown.
    gap: "float | None"
    #: Why not, or ``""``.
    reason: str
    #: A shape at which something is higher, or that was not settled.
    shape: "float | None"
    #: How many ranges of shapes were looked at.
    ranges: int
    #: From this shape on theorem 3 is used.
    far: "float | None" = None


# -- the best scale and coefficients at a shape -------------------------------


def _slopes(rows: Rows, s: float, floor: float = 0.0) -> "tuple[Array, Array]":
    """What ``h`` and ``H`` read of ``(t, beta)``. ``floor`` is added to
    ``e^{s y}`` in the limits, not in what ``H`` costs: the first balance of
    theorem 1 then holds with an inequality, and the ceiling is higher; but
    numbers of 1e-50 need not cancel."""
    e = np.exp(s * np.log(rows.x / rows.x.max())) + floor
    h = np.column_stack([s * e / rows.x, rows.Z])
    H = np.column_stack([e, rows.x[:, None] * rows.Z])
    return h, H


def best_at(rows: Rows, s: float, floor: float = 0.0) -> Any:
    """``(t, beta)`` close to the best at the shape ``s``, by Newton's steps
    on the log-likelihood with a small multiple of the logs of the limits
    added; ``None`` where none is found."""
    A, B = _slopes(rows, s, floor)
    d, N = A.shape[1], rows.x.size
    gain, loss = rows.n * rows.failed, rows.n @ B
    loss[0] = rows.n @ np.exp(s * np.log(rows.x / rows.x.max()))
    # (each column in units of its size)
    unit = 1.0 / np.maximum(
        np.maximum(np.max(np.abs(A), axis=0), np.max(np.abs(B), axis=0)),
        1e-300,
    )
    A, B, loss = A * unit, B * unit, loss * unit
    p = np.zeros(d)
    p[0] = np.sum(gain) / max(rows.n @ B[:, 0], 1e-300)
    cost = 1e-2 * np.sum(gain)
    last = _COST / (2.0 * N)

    def value(p: Array, cost: float) -> float:
        h, H = A @ p, B @ p
        if not (np.all(h > 0) and np.all(H > 0)):
            return -np.inf
        return float(
            (gain + cost) @ np.log(h) + cost * np.sum(np.log(H)) - loss @ p
        )

    while True:
        cost = max(cost * 0.05, last)
        for _ in range(200):
            h, H = A @ p, B @ p
            u, v = (gain + cost) / h, cost / H
            g = u @ A + v @ B - loss
            M = (A * (u / h)[:, None]).T @ A + (B * (v / H)[:, None]).T @ B
            # (the sizes of t and beta can be 1e20 apart)
            size = np.sqrt(np.diag(M))
            try:
                step = np.linalg.solve(M / np.outer(size, size), g / size)
            except np.linalg.LinAlgError:
                return None
            step = step / size
            fall = float(g @ step)
            if not np.isfinite(fall):
                return None
            if fall < 1e-3 * cost:
                # (close by: whole steps are safe, and square the distance)
                p = p + step
                if fall < 1e-22:
                    break
                continue
            dh, dH = A @ step, B @ step
            with np.errstate(divide="ignore", invalid="ignore"):
                room = min(
                    float(np.min(np.where(dh < 0, -h / dh, np.inf))),
                    float(np.min(np.where(dH < 0, -H / dH, np.inf))),
                )
            far, now = min(1.0, 0.95 * room), value(p, cost)
            while far > 1e-12 and not (
                value(p + far * step, cost) > now + 1e-4 * far * fall
            ):
                far *= 0.5
            if far <= 1e-12:
                break
            p = p + far * step
        if cost == last:
            break
    if np.any(A @ p <= 0) or np.any(B @ p <= 0):
        return None
    return p * unit


# -- the ceiling over a range of shapes ---------------------------------------


class _Set(NamedTuple):
    """Multipliers at the middles of some ranges of shapes."""

    #: (ranges, rows): of ``h >= 0``, the failures' own included, and of
    #: ``H >= 0``
    on_h: Array
    on_H: Array
    #: (ranges,): what was added to ``e^{s y}`` in the limits
    floor: "Array | float" = 0.0


def _multipliers(
    rows: Rows, p: Array, s: float, floor: float = 0.0
) -> "tuple[Array, Array]":
    A, B = _slopes(rows, s, floor)
    cost = _COST / (2.0 * rows.x.size)
    return (rows.n * rows.failed + cost) / (A @ p), cost / (B @ p)


def _parts(rows: Rows, y: Iv, s: Any, floor: Any = None) -> "tuple[Any, Any]":
    """``s e^{s y} / x`` and ``e^{s y}``, with ``floor`` added to the
    exponential."""
    e = en.exp(s * y)
    if floor is not None:
        e = e + Iv(floor)
    return e * s / en.constant(rows.x), e


class Plan(NamedTuple):
    """The numbers of theorem 2, for each range. Nothing is proven by them,
    and :func:`ceiling_of` holds for any."""

    #: The shape in the range that the multipliers are written about
    c: Array
    #: ``w_0`` and ``w_1``: those of ``h``, then those of ``H``
    moved: Array
    turned: Array
    D: Array
    M: Array
    #: What each balance is multiplied by
    unit: Array
    floor: Array


def plan(rows: Rows, lo: Array, hi: Array, q: _Set) -> Plan:
    """How the multipliers have to move with the shape, in doubles."""
    k, d = lo.size, rows.Z.shape[1] + 1
    x, n = rows.x, rows.n
    c = np.clip(0.5 * (lo + hi), lo, hi)
    with np.errstate(all="ignore"):
        e = np.exp(c[:, None] * np.log(x / x.max()))
        floor = np.broadcast_to(q.floor, (k,))[:, None]
        G = np.empty((k, d, 2 * x.size))
        G[:, 0, : x.size] = c[:, None] * (e + floor) / x
        G[:, 0, x.size :] = e + floor
        G[:, 1:, : x.size] = rows.Z.T
        G[:, 1:, x.size :] = (x[:, None] * rows.Z).T
        w = np.concatenate([q.on_h, q.on_H], axis=1)
        W = w * w / np.maximum(np.concatenate([n, n]), 1e-300)
        W[:, x.size :] = w[:, x.size :] ** 2
        W[:, : x.size][:, ~rows.failed] = w[:, : x.size][:, ~rows.failed] ** 2
        # (each balance in units of its own size)
        unit = 1.0 / np.sqrt(np.einsum("kij,kj->ki", G * G, W))
        unit = np.where(np.isfinite(unit), unit, 0.0)
        G = G * unit[:, :, None]
        D = np.einsum("kij,kj->kij", G, W).transpose(0, 2, 1)
        GD = G @ D
        sound = np.all(np.isfinite(GD), axis=(1, 2))
        M = np.full_like(GD, np.nan)
        M[sound] = finite_pinv(GD[sound])
        # Columns of D: the moves; first what is missing at c, then its slope
        want = np.empty((k, d))
        want[:, 0] = e @ n
        want[:, 1:] = (n * x) @ rows.Z
        want = want * unit
        at = np.einsum("kij,kj->ki", M, want - np.einsum("kij,kj->ki", G, w))
        ly = np.log(x / x.max())
        dG = np.zeros((k, 2 * x.size))
        dG[:, : x.size] = (e * (1.0 + c[:, None] * ly) + floor) / x
        dG[:, x.size :] = e * ly
        moved = w + np.einsum("kij,kj->ki", D, at)
        slope = np.zeros((k, d))
        slope[:, 0] = (e * ly) @ n - np.sum(dG * moved, axis=1)
        slope = slope * unit
        by = np.einsum("kij,kj->ki", M, slope)
    bad = ~(
        np.all(np.isfinite(D), axis=(1, 2))
        & np.all(np.isfinite(M), axis=(1, 2))
        & np.all(np.isfinite(by) & np.isfinite(at), axis=1)
    )
    for a in (D, M, at, by, moved):
        a[bad] = 0.0
    turned = np.einsum("kij,kj->ki", D, by)
    unit = np.where(bad[:, None], 0.0, unit)
    return Plan(c, moved, turned, D, M, unit, floor)


def over_ranges(rows: Rows, lo: Array, hi: Array, q: _Set) -> Array:
    """The ceiling of theorem 2 over each range of shapes; infinite where it
    is not shown."""
    return ceiling_of(rows, lo, hi, plan(rows, lo, hi, q))


def ceiling_of(rows: Rows, lo: Array, hi: Array, by: Plan) -> Array:
    """Theorem 2 for the numbers ``by``, in ranges. (Those that are not
    finite were made 0, with which nothing is shown.)"""
    k, d = lo.size, rows.Z.shape[1] + 1
    y, x, n = rows.y, rows.x, rows.n
    out, first = np.full(k, np.inf), x.size
    c, moved, turned, D, M, unit, floor = by

    def multipliers(s: Any) -> "tuple[Any, Any]":
        ds = s - Iv(c[:, None])
        return (
            ds * Iv(turned[:, :first]) + Iv(moved[:, :first]),
            ds * Iv(turned[:, first:]) + Iv(moved[:, first:]),
        )

    def missing(j: int) -> Any:
        """What the ``j``-th balance lacks."""

        def terms(p: Any) -> Any:
            s = p[0]
            on_h, on_H = multipliers(s)
            if j == 0:
                a, b = _parts(rows, y, s, floor)
                e = _parts(rows, y, s)[1]
                return [e * n, -(on_h * a), -(on_H * b)]
            z = rows.Z[:, j - 1]
            xz = Iv(x) * z
            return [
                (s * 0.0 + 1.0) * (xz * n),
                -(on_h * z),
                -(on_H * xz),
            ]

        return terms

    L, U = lo[:, None], hi[:, None]
    half = Iv(-(r := np.nextafter(np.maximum(hi - c, c - lo), np.inf)), r)
    middle = c[:, None]
    lack = []
    for j in range(d):
        near = evaluate(missing(j), middle, middle, 1)
        over = evaluate(missing(j), L, U, 2)
        assert near.slope is not None and over.bend is not None
        lack.append(
            (
                near.value
                + near.slope[:, 0] * half
                + over.bend[:, 0, 0] * half.square() * 0.5
            )
            * unit[:, j]
        )
    # The rest is made up by a further move D l with (G(s) D) l = lack: l is
    # M lack to within |1 - M G(s) D| of itself
    S = Iv(L, U)
    a, b = _parts(rows, y, S, floor)
    first_guess = [
        sum(
            (Iv(M[:, i, j]) * lack[j] for j in range(1, d)),
            Iv(M[:, i, 0]) * lack[0],
        )
        for i in range(d)
    ]
    cells = []
    for i in range(d):
        row = []
        for j in range(d):
            top = (a * Iv(D[:, :first, j])).sum() + (
                b * Iv(D[:, first:, j])
            ).sum()
            total = Iv(M[:, i, 0]) * (top * unit[:, 0])
            for m in range(1, d):
                z = rows.Z[:, m - 1]
                part = (Iv(D[:, :first, j]) * z).sum() + (
                    Iv(D[:, first:, j]) * (Iv(x) * z)
                ).sum()
                total = total + Iv(M[:, i, m]) * (part * unit[:, m])
            row.append(Iv((total - float(i == j)).size))
        cells.append(sum(row[1:], row[0]).hi)
    e_all = np.max(np.array(cells), axis=0)
    size = np.max(np.array([g.size for g in first_guess]), axis=0)
    ok = e_all < 0.5
    with np.errstate(all="ignore"):
        off = np.where(ok, (Iv(e_all) * Iv(size) / (1.0 - Iv(e_all))).hi, 0.0)
    more: Any = None
    for i in range(d):
        g = first_guess[i] + Iv(-off, off)
        g = Iv(g.lo[:, None], g.hi[:, None])
        part = Iv(D[:, :, i]) * g
        more = part if more is None else more + part
    on_h, on_H = multipliers(S)
    all_h = on_h + more[:, :first]
    all_H = on_H + more[:, first:]
    ok &= np.all(all_h.lo > 0, axis=1) & np.all(all_H.lo >= 0, axis=1)
    if not np.any(ok):
        return out
    f = rows.failed
    nf = n[f]
    guard = np.where(ok[:, None], 0.0, 1.0)

    def value(p: Any) -> Any:
        # - sum n (1 + log(q / n)), without the further move
        ds = p[0] - Iv(c[:, None])
        own = ds * Iv(np.where(ok[:, None], turned[:, :first], 0.0)[:, f])
        own = own + Iv((moved[:, :first] * (1 - guard) + guard)[:, f])
        return -((en.log(own / en.constant(nf)) + 1.0) * nf)

    near = evaluate(value, middle, middle, 1)
    over = evaluate(value, L, U, 2)
    assert near.slope is not None and over.bend is not None
    found = (
        near.value
        + near.slope[:, 0] * half
        + over.bend[:, 0, 0] * half.square() * 0.5
    )
    # log(q + m) >= log q - |m| / (q - |m|)
    low = Iv(np.where(ok[:, None], all_h.lo, 1.0)[:, f])
    lost = Iv(np.where(ok[:, None], more[:, :first].size, 0.0)[:, f]) / low
    found = found + (lost * nf).sum()
    out[ok] = found.hi[ok]
    return np.where(np.isnan(out), np.inf, out)


# -- shapes next to 0, and far up ---------------------------------------------


def next_to_0(rows: Rows, end: float, q: "tuple[Array, Array]") -> float:
    """The ceiling of theorem 4 over the shapes from 0 to ``end``, by the
    multipliers ``q`` of a larger shape, those of ``H >= 0`` left out."""
    x, n, Z = rows.x, rows.n, rows.Z
    p = Z.shape[1]
    on_h = q[0]
    # The covariates' balances are made exact by a move D l of the
    # multipliers, as in theorem 2
    D = on_h[:, None] ** 2 * Z / np.where(rows.failed, n, 1.0)[:, None]
    with np.errstate(all="ignore"):
        unit = 1.0 / np.sqrt(np.sum(Z * D, axis=0))
        D = D * unit
        ZD = (Z * unit).T @ D
    if not (np.all(np.isfinite(D)) and np.all(np.isfinite(ZD))):
        return np.inf
    M = finite_pinv(ZD)
    lack = [
        ((Iv(x) * Z[:, j] * n).sum() - (Iv(on_h) * Z[:, j]).sum()) * unit[j]
        for j in range(p)
    ]
    off = 0.0
    for i in range(p):
        row = Iv(0.0)
        for j in range(p):
            cell = Iv(0.0)
            for m in range(p):
                part = (Iv(Z[:, m]) * D[:, j]).sum() * unit[m]
                cell = cell + Iv(M[i, m]) * part
            row = row + Iv((cell - float(i == j)).size)
        if not float(row.hi) < 0.5:
            return np.inf
        off = max(off, float(row.hi))
    first = [
        sum((Iv(M[i, j]) * lack[j] for j in range(p)), Iv(0.0))
        for i in range(p)
    ]
    size = max(float(g.size) for g in first)
    more = float((Iv(off) * size / (1.0 - Iv(off))).hi)
    all_h = Iv(on_h)
    for i in range(p):
        all_h = all_h + Iv(D[:, i]) * (first[i] + Iv(-more, more))
    if not (np.all(all_h.lo >= 0) and np.all(all_h.lo[rows.failed] > 0)):
        return np.inf
    s = Iv(np.zeros(1), np.full(1, end))
    y = rows.y
    a, b = _parts(rows, y, Iv(s.lo[:, None], s.hi[:, None]))
    left = (a * all_h).sum() - (b * n).sum()
    if not left.hi[0] <= 0:
        return np.inf
    f = rows.failed
    nf = n[f]
    return float((-((en.log(all_h[f] / en.constant(nf)) + 1.0) * nf)).sum().hi)


class Balance(NamedTuple):
    """Units with weights above 0 whose covariates, so weighted, add to
    exactly 0. The first is the one it was looked for."""

    units: "list[int]"
    #: Exact, the first 1
    weights: "list[Fraction]"


def _exact(Z: Array, units: "list[int]") -> "list[Fraction] | None":
    """The weights of ``units`` that balance, the first 1, worked out in
    fractions; ``None`` where there are none above 0."""
    rows = [[Fraction(float(v)) for v in Z[u]] for u in units]
    k, p = len(units) - 1, Z.shape[1]
    # p equations in the weights of the others
    table = [
        [rows[i + 1][j] for i in range(k)] + [-rows[0][j]] for j in range(p)
    ]
    at = 0
    for i in range(k):
        pick = next((j for j in range(at, p) if table[j][i] != 0), None)
        if pick is None:
            return None
        table[at], table[pick] = table[pick], table[at]
        head = table[at][i]
        table[at] = [v / head for v in table[at]]
        for j in range(p):
            if j != at and table[j][i] != 0:
                by = table[j][i]
                table[j] = [v - by * w for v, w in zip(table[j], table[at])]
        at += 1
    if any(table[j][k] != 0 for j in range(at, p)):
        return None
    found = [Fraction(1)] + [table[i][k] for i in range(k)]
    # (nor any that no double is as large as)
    return found if all(0 < w < _LARGEST for w in found) else None


def balance_of(
    rows: Rows, unit: int, among: Array, cost: Array
) -> "Balance | None":
    """A balance that holds ``unit`` and some of ``among``, with the least
    ``cost`` in all; ``None`` where none is found."""
    Z = rows.Z
    if not np.any(Z[unit]):
        return Balance([unit], [Fraction(1)])
    among = among[among != unit]
    if not among.size:
        return None
    if Z.shape[1] == 1:
        z = Z[among, 0]
        other = among[z * np.sign(Z[unit, 0]) < 0]
        if not other.size:
            return None
        k = int(other[np.argmin(cost[other] / np.abs(Z[other, 0]))])
        weights = _exact(Z, [unit, k])
        return None if weights is None else Balance([unit, k], weights)
    size = np.max(np.abs(Z), axis=0)
    size = np.where(size > 0, size, 1.0)
    scale = np.max(cost[among])
    found = linprog(
        cost[among] / scale,
        A_eq=(Z[among] / size).T,
        b_eq=-Z[unit] / size,
        method="highs-ds",
    )
    if found.status != 0:
        return None
    kept = among[found.x > 1e-9 * np.max(found.x)]
    units = [unit, *(int(k) for k in kept)]
    weights = _exact(Z, units)
    return None if weights is None else Balance(units, weights)


def _above(w: Fraction) -> Iv:
    """The range of a fraction above 0."""
    v = float(w)
    return Iv(np.nextafter(v, 0.0), np.nextafter(v, np.inf))


def late_balances(rows: Rows, most: int = 5) -> "list[Balance]":
    """Theorem 3's ``B``: of units seen no earlier than the last failure."""
    x = rows.x
    last = np.flatnonzero(x >= np.max(x[rows.failed]))
    last = last[np.argsort(-x[last], kind="stable")]
    found: list[Balance] = []
    for k in last:
        one = balance_of(rows, int(k), np.arange(x.size), 1.0 / (rows.n * x))
        if one is not None:
            found.append(one)
        if len(found) == most:
            break
    return found


def early_balances(rows: Rows, most: int = 200) -> "list[Balance]":
    """Theorem 3's ``B_f``, for the failures that are in a balance: each with
    its last age as early as it can be."""
    x = rows.x
    order = np.argsort(x, kind="stable")
    found = []
    for f in np.flatnonzero(rows.failed)[:most]:
        first = int(np.searchsorted(x[order], x[f], side="right"))
        low, high, best = first, x.size, None
        while low <= high:
            middle = (
                low if best is None and low == first else (low + high) // 2
            )
            one = balance_of(rows, int(f), order[:middle], 1.0 / x)
            if one is None:
                low = middle + 1
            else:
                best, high = one, middle - 1
        if best is not None:
            found.append(best)
    return found


def far_up(
    rows: Rows, S: float, late: Balance, early: "list[Balance]"
) -> float:
    """The ceiling of theorem 3 for every shape of ``S`` and more."""
    x, n = rows.x, rows.n
    X = en.constant(x)
    k = late.units[0]
    # The failures whose hazard falls with the shape
    small, rate = Iv(0.0), Iv(0.0)
    alone = rows.failed.copy()
    for units, weights in early:
        b = units[int(np.argmax(x[units]))]
        if not x[b] < x[k]:
            continue
        f = units[0]
        A = Iv(0.0)
        for i, w in zip(units, weights):
            A = A + _above(w) / X[i]
        alone[f] = False
        small = small + en.log(A) * float(n[f])
        rate = rate + en.log(X[k] / X[b]) * float(n[f])
    share = np.ones(x.size)
    for i in late.units:
        if alone[i]:
            share[i] = 0.5
    # What of n H the units of the late balance keep
    keep = np.where(alone, 1.0 - share, 1.0)
    least = [
        (Iv(n[i] * keep[i]) * X[i] / _above(w)).lo
        for i, w in zip(late.units, late.weights)
    ]
    kappa = Iv(float(min(least))) / X[k]
    N = Iv(n[rows.failed]).sum()
    if not (rate.lo > 0 and S >= max(1.0, float((N / rate).hi))):
        return np.inf
    s = Iv(S)
    base = small - rate * s
    if np.any(alone):
        base = base - (en.log(X[alone] * share[alone]) * n[alone]).sum()
    more = N * (en.log(s * N / kappa) - 1.0)
    return float((base + Iv(max(more.lo, 0.0), max(more.hi, 0.0))).hi)


def log_likelihood(rows: Rows, s: float, t: float, beta: Array) -> Iv:
    """At a point, in ranges; nothing is known of it where a limit could be
    broken."""
    a, b = _parts(rows, rows.y, Iv(s))
    more = Iv(np.zeros(rows.x.size))
    for j, one in enumerate(np.atleast_1d(beta)):
        more = more + Iv(float(one)) * rows.Z[:, j]
    h, H = a * Iv(t) + more, b * Iv(t) + more * Iv(rows.x)
    f = rows.failed
    if not (np.all(h.lo >= 0) and np.all(H.lo >= 0)):
        return Iv(-np.inf, np.inf)
    return (en.log(h[f]) * rows.n[f]).sum() - (H * rows.n).sum()


def ceiling(
    rows: Rows, s: float, level: float, within: float = 1e-6
) -> Ceiling:
    """Whether nothing is more than ``within`` above ``level``, the
    log-likelihood of a fit with the shape ``s``."""
    if not trusted():
        return Ceiling(None, _NOT_TRUSTED, None, 0)
    K = level + 0.999 * within
    by = late_balances(rows)
    if not by:
        return Ceiling(None, "the last unit is in no balance", None, 0)
    early = early_balances(rows)
    if not early:
        return Ceiling(None, "no failure is in a balance", None, 0)
    S = 1.25 * max(s, 1.0)
    while True:
        top = min(far_up(rows, S, one, early) for one in by)
        if top <= level:
            break
        S *= 1.1
        if S > 1e6:
            return Ceiling(None, "no ceiling for large shapes", None, 0)
    small = 0.5 * min(s, 1.0)
    looked = 0
    best = top
    while True:
        p = best_at(rows, small)
        looked += 1
        if p is not None:
            low = next_to_0(rows, 0.5 * small, _multipliers(rows, p, small))
            if low <= level:
                best = max(best, low)
                break
        small *= 0.5
        if small < 1e-6:
            return Ceiling(None, "no ceiling for shapes next to 0", None, 0)
    # The rest, from the fit out both ways
    edge = 0.5 * small
    grid = np.unique(np.r_[np.geomspace(edge, S, 40), s * 0.999, s * 1.001])
    grid = np.unique(np.r_[edge, grid[(grid > edge) & (grid < S)], S])
    # (with the floor far above the fit's shape, where all is much lower)
    waiting = [
        (a, b, _FLOOR if a > 1.5 * s else 0.0)
        for a, b in zip(grid[:-1], grid[1:])
    ]
    while waiting:
        now, waiting = waiting[-_AT_ONCE:], waiting[:-_AT_ONCE]
        lo, hi, floor = (np.array([w[j] for w in now]) for j in range(3))
        looked += lo.size
        if looked > RANGES:
            return Ceiling(None, "out of steps", float(lo[0]), looked, S)
        on_h = np.ones((lo.size, rows.x.size))
        on_H = np.ones((lo.size, rows.x.size))
        known = np.zeros(lo.size, dtype=bool)
        for i in range(lo.size):
            c = 0.5 * (lo[i] + hi[i])
            p = best_at(rows, c, floor[i])
            if p is None:
                continue
            known[i] = True
            on_h[i], on_H[i] = _multipliers(rows, p, c, floor[i])
            if log_likelihood(rows, c, p[0], p[1:]).lo > K:
                return Ceiling(None, "higher", float(c), looked, S)
        tops = over_ranges(rows, lo, hi, _Set(on_h, on_H, floor))
        done = known & (tops <= K)
        best = max(best, float(np.max(tops[done], initial=-np.inf)))
        for k in np.flatnonzero(~done):
            a, b, with_floor = now[k]
            if with_floor and b - a < _NARROW * b:
                waiting.append((a, b, 0.0))
                continue
            c = 0.5 * (a + b)
            if not a < c < b or b - a < 1e-9 * b:
                return Ceiling(None, "not settled", float(c), looked, S)
            waiting += [(a, c, with_floor), (c, b, with_floor)]
    gap = float(np.nextafter(best - level, np.inf))
    return Ceiling(max(gap, 0.0), "", None, looked, S)


def rows_of(model: Any) -> "Rows | str":
    """The rows of an additive hazards fit, or why it is not covered."""
    if getattr(model, "kind", None) != ADDITIVE_HAZARD:
        return "this is not an additive hazards model"
    fitter = model.model
    if family_of(fitter.dist) != "Weibull_":
        return "the proof is of a Weibull baseline only"
    if any(v == v for v in dict(getattr(model, "fixed", {})).values()):
        return "a parameter is held at a value (``fixed``)"
    center = getattr(model, "center", None)
    if center is not None and np.any(np.asarray(center, dtype=float)):
        return (
            "the covariates are measured from their means: fit with "
            "``center=False``"
        )
    data = model.data
    n = np.asarray(data._likelihood_counts(), dtype=float)
    x, c = np.asarray(data.x, dtype=float), np.asarray(data.c)
    x = x[:, 0] if x.ndim == 2 else x
    # (a unit still running at 0 says nothing, and without its limit the
    # ceiling is no lower)
    kept = (n > 0) & ~((c == 1) & (x == 0))
    t = np.asarray(data.t, dtype=float)[kept]
    if not np.all(np.isin(c[kept], (0, 1))) or np.any(
        (t[:, 0] > 0) | np.isfinite(t[:, 1])
    ):
        return (
            "there are left-censored or interval-censored rows, late entries "
            "or windows, and the proof is of failures and right-censored rows "
            "only"
        )
    Z = np.asarray(data.Z, dtype=float)[kept]
    if np.linalg.matrix_rank(Z) < Z.shape[1]:
        return "one covariate is made of the others"
    rows = Rows(x[kept], c[kept] == 0, n[kept], Z)
    if not (
        np.any(rows.failed)
        and np.all(rows.x > 0)
        and np.all(np.isfinite(rows.x) & np.isfinite(rows.n))
        and np.any(Z)
    ):
        return "there is no failure at an age above 0, or no covariate"
    return rows


def check_shapes(model: Any, within: float = 1e-6) -> Ceiling:
    """The ceiling of an additive hazards fit with a Weibull baseline, over
    every shape, scale and coefficient. ``within`` is in units of a mean
    weight of 1, and the gap in the model's own, as its ``maximum_gap``.

    Examples
    --------
    >>> import numpy as np
    >>> import surpyval as sp
    >>> from surpyval.univariate.regression.additive_hazards import (
    ...     _shape_ceiling,
    ... )
    >>> x = np.array([1.2, 2.0, 2.9, 3.1, 4.4, 5.0, 1.0, 1.7, 2.2, 6.0])
    >>> Z = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 0.0])
    >>> c = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    >>> model = sp.WeibullAH.fit(x, Z[:, None], c=c)
    >>> found = _shape_ceiling.check_shapes(model)
    >>> found.gap < 1e-6
    True
    """
    rows = rows_of(model)
    if isinstance(rows, str):
        return Ceiling(None, rows, None, 0)
    alpha, shape, *beta = (float(v) for v in np.asarray(model.params))
    if not (alpha > 0 and shape > 0 and np.all(np.isfinite(beta))):
        return Ceiling(None, "the fit has no finite parameters", None, 0)
    t = float(np.exp(shape * np.log(np.max(rows.x) / alpha)))
    here = log_likelihood(rows, shape, t, np.array(beta))
    unit, short = as_weighted(1.0, model.data.n, model.data.w), 0.0
    if not np.isfinite(here.lo):
        # A fit held where a hazard is 0 can be past it by a rounding: a
        # point inside, and by how much the fit as reported is short of it
        near = best_at(rows, shape)
        if near is not None:
            here = log_likelihood(rows, shape, near[0], near[1:])
        if not np.isfinite(here.lo):
            return Ceiling(None, "the fit is outside the model", None, 0)
        # (reported with the weights as given; here they have a mean of 1)
        own = -float(model.neg_ll()) / unit
        short = max(float(here.hi) - own, 0.0) + 1e-9 * max(abs(own), 1.0)
        if not short < 0.5 * within:
            return Ceiling(None, "higher", shape, 0)
    found = ceiling(rows, shape, float(here.lo), within - short)
    if found.gap is None:
        return found
    gap = float((Iv(found.gap) + short).hi)
    return found._replace(gap=float((Iv(gap) * unit).hi))
