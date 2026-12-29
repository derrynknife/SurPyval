"""The Gaussian copula of several series, some rows censored: whether its
log-likelihood has a highest point, the margins held, and whether a fit is
proven to be it.

With every row observed in every series that is
:func:`._proof.prove_correlation`. A censored row's likelihood is an integral
of the normal density over a box, and the argument goes on because of a bound
on how far it can curve up.

*A censored row.* Along a line ``R + t E`` of correlation matrices, with ``M =
R^(-1/2) E R^(-1/2)`` and ``q = R^(-1/2) z``, the log ``l`` of the normal
density at ``z`` has ``l' = (q' M q - tr M)/2`` and ``l'' = tr M^2 / 2 - q' M^2
q``. For the integral ``P`` of the density over the censored coordinates,
``(log P)'' = E[l''] + Var[l']``, both under the normal law restricted to the
box. That law's density is log-concave, so by the inequality of Brascamp and
Lieb (1976) the variance is at most ``E[g' H^-1 g]``, ``g`` the gradient of
``l'`` in the censored coordinates and ``H`` the block of ``R^-1`` that belongs
to them. ``g' H^-1 g`` is the squared length of a projection of ``M q``, so at
most ``q' M^2 q``. The two cancel::

    (log P)'' <= tr M^2 / 2 ,

whatever is censored and wherever.

*Where the sum is concave.* Let ``W`` be the matrix of mean products of the
``N`` rows observed in every series, and ``C`` the number of the others. Where
every eigenvalue ``m`` of ``R^-1 W`` is at least ``m_0``, the ``N`` rows curve
down by ``N (m_0 - 1/2) tr M^2`` or more. So the log-likelihood is strictly
concave on ``{R : W - m_0 R positive semidefinite}``, a convex set, for any
``m_0 > (1 + C/N)/2``.

*Everything as good as the fit is in it.* A row observed in ``k >= 2`` series
but not all is at most as likely as their density: at most ``-log det R / 2 +
|z|^2 (1 - 1/k) / 2``, as the determinant of a correlation matrix is at most
that of any block and no eigenvalue of the block is above ``k``. One observed
in one is a chance given that series, at most 1 (it can be far above the chance
of what it says of another series alone), and one observed in none is at most
the chance of what it says of any one series. With ``P`` of the first kind, ``s
= 1 + P/N`` and ``g(m) = m - s log m``, that gives

    L(R) <= a constant - N/2 sum g(m_j) .

``g`` is least at ``s``. So the ``R`` as good as the fit have every ``m``
between two numbers. That says more of the rows. Take those whose least ``m``
is in a small range ``[a, a']`` and the others at most ``b``. Then ``W/b <= R
<= W/a`` as matrices, and so are their blocks: with ``V`` the block of ``W``, a
partly observed row is at most ``(k log b - log det V - a z' V^-1 z +
|z|^2)/2``. And the normal density with ``R`` is nowhere more than ``(prod m_j
/ a^D)^(1/2)`` times that with ``W/a``, so neither is any row's likelihood.
With the lower of the two for a constant and ``s = 1``, the sum of the ``g(m_j)
- 1`` has less room, of which the least ``m`` takes ``g(a') - 1``: that brings
``b`` down, and so on until there is no room, and the range is ruled out. When
all up to ``m_0`` are, the ceiling for concave functions
(``maximum_proof.prove``) finishes it. With few rows censored that is so; with
more it is not shown, and nothing is said.

*A maximum exists* (:func:`exists`) wherever ``W`` is not singular: as ``R``
comes near a singular matrix, its least eigenvalue ``e``, the ``N`` rows' fall
as ``1/e``, and the others rise as ``log(1/e)`` at most.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from scipy.linalg import eigh
from scipy.special import ndtr, ndtri

from surpyval.utils import maximum_proof

from .copula import _U_CLIP

#: The least eigenvalue of ``W``, as a share of its largest, that is not taken
#: for a rounding of 0
_NOT_SINGULAR = 1e-10

#: The steps in which :func:`within` goes up, and the most rounds in each
_SLICE, _ROUNDS = 0.01, 20

#: The steps of the differences that give the slope and the curvature of the
#: censored rows' log-likelihood, in the correlations
_STEP, _WIDE_STEP = 3e-5, 1e-3


class Rows:
    """The rows as the argument sees them."""

    def __init__(self, dims: list, weights: Any) -> None:
        c = np.column_stack([np.asarray(d["c"]) for d in dims])
        n = np.asarray(weights, dtype=float)
        self.known = not any(d["has_trunc"] for d in dims)
        self.whole = (c == 0).all(axis=1) & (n > 0)
        self.rest = ~self.whole & (n > 0)
        self.N = float(n[self.whole].sum())
        self.C = float(n[self.rest].sum())
        u = np.column_stack([np.asarray(d["u"], float) for d in dims])
        z = ndtri(u)
        zw = z[self.whole]
        D = c.shape[1]
        self.W = (
            (zw.T * n[self.whole]) @ zw / self.N
            if self.N
            else np.zeros((D, D))
        )
        # What bounds the rows that are not observed in every series: the
        # density of those observed, 1 for one, and for none the chance of
        # what is said of any one series
        seen = c == 0
        self.k = seen.sum(axis=1)[self.rest]
        self.seen, self.z, self.n = seen[self.rest], z[self.rest], n[self.rest]
        self.size = np.where(self.seen, self.z**2, 0.0).sum(axis=1)
        self.partly = float(self.n[self.k >= 2].sum())
        self.chance = np.ones(self.n.size)
        self.rows: list[dict] = []
        for d in dims:
            d = {
                name: v[self.rest] if isinstance(v, np.ndarray) else v
                for name, v in d.items()
            }
            d["logf"] = np.zeros(self.n.size)
            self.rows.append(d)
            for code, p in (
                (1, 1.0 - d["u"]),
                (-1, d["u"]),
                (2, d["uhi"] - d["ulo"]),
            ):
                own = np.where(d["c"] == code, p, 1.0)
                self.chance = np.minimum(self.chance, own)
        # (given the one series observed, the chance of what is said of
        # another can be near 1, however small it is without that)
        self.chance[self.k == 1] = 1.0
        self.sure = 0.5 * self.N * float(np.trace(self.W))

    def first(self) -> float:
        """The constant of the first bound."""
        k = np.maximum(self.k, 1)
        each = np.where(
            self.k >= 2,
            0.5 * self.size * (1.0 - 1.0 / k),
            np.log(np.maximum(self.chance, 1e-300)),
        )
        return self.sure + float(self.n @ each)

    def given(
        self, family: Any, W: npt.NDArray, a: float, up: float, b: float
    ) -> float:
        """The constant, for the ``R`` with the least ``m`` between ``a`` and
        ``up`` and the others at most ``b``."""
        D = W.shape[0]
        # (the log of the product of the m)
        product = np.log(up) + (D - 1) * np.log(b)
        whole = product - np.linalg.slogdet(W)[1]
        each = np.log(np.maximum(self.chance, 1e-300))
        for on in np.unique(self.seen[self.k >= 2], axis=0):
            at = (self.seen == on).all(axis=1)
            V, z = W[np.ix_(on, on)], self.z[at][:, on]
            squares = np.einsum("ij,ij->i", z @ np.linalg.inv(V), z)
            shared = on.sum() * np.log(b) - np.linalg.slogdet(V)[1]
            shared = min(shared, whole)
            each[at] = 0.5 * (self.size[at] - a * squares + shared)
        # The normal density with R is at most (prod m_j/a)^(1/2) times that
        # with W/a
        sd = np.sqrt(np.diag(W) / a)
        scaled = []
        jacobian = np.zeros(self.n.size)
        for d, s, z, on in zip(self.rows, sd, self.z.T, self.seen.T):
            new = {
                **d,
                **{
                    name: np.clip(
                        ndtr(ndtri(d[name]) / s), _U_CLIP, 1.0 - _U_CLIP
                    )
                    for name in ("u", "ulo", "uhi")
                },
            }
            scaled.append(new)
            jacobian += np.where(
                on, 0.5 * z * z * (1.0 - 1.0 / s**2) - np.log(s), 0.0
            )
        corr = W / np.sqrt(np.outer(np.diag(W), np.diag(W)))
        entries = [corr[i, j] for i, j in family.pairs]
        known = np.ones(self.n.size, dtype=bool)
        other = _unstructured(family)._rows_loglik(entries, scaled, known)
        other = other + jacobian + 0.5 * (product - D * np.log(a)) + 1e-9
        # (not where a probability is at the clip, or its value a floor)
        inside = np.ones(self.n.size, dtype=bool)
        for old, new in zip(self.rows, scaled):
            for name in ("u", "ulo", "uhi"):
                for p in (old[name], new[name]):
                    inside &= (p > _U_CLIP) & (p < 1.0 - _U_CLIP)
        other = np.where(known & inside & np.isfinite(other), other, np.inf)
        return self.sure + float(self.n @ np.minimum(each, other))

    def regular(self) -> bool:
        """Whether ``W`` is shown not to be singular."""
        if not self.N or not np.isfinite(self.W).all():
            return False
        m = np.linalg.eigvalsh(self.W)
        return bool(m[0] > _NOT_SINGULAR * m[-1])


def _unstructured(family: Any) -> Any:
    return type(family)(family.name, family.n_axes, "unstructured")


def exists(dims: list, weights: Any) -> bool | None:
    """``True`` where the likelihood is proven to have a maximum over the
    correlation matrices, of either structure; ``None`` where it is not."""
    rows = Rows(dims, weights)
    return True if rows.known and rows.regular() else None


def within(
    family: Any, rows: Rows, W: npt.NDArray, value: float
) -> float | None:
    """``m_0``, where every correlation matrix with a log-likelihood of at
    least ``value`` is shown to be where it is concave; else ``None``."""
    if not rows.C < rows.N:
        return None
    least = 0.5 * (1.0 + rows.C / rows.N) + 1e-6
    D = W.shape[0]
    logdet = float(np.linalg.slogdet(W)[1])

    def room(most: float, s: float) -> float:
        """What the sum of the ``g(m_j) - g(s)`` can be."""
        top = most - 0.5 * rows.N * logdet
        # (with the rounding of sums of this size)
        slack = 1e-10 * (1.0 + abs(top) + abs(value))
        return (2.0 * (top - value) + slack) / rows.N - D * _g(s, s)

    s = 1.0 + rows.partly / rows.N
    left = room(rows.first() - 0.5 * rows.partly * logdet, s)
    a, most_b = _range(s, max(left, 0.0))
    # Now the matrices whose least m is in [a, a + _SLICE], then the next, ...
    while a < least:
        up, b = min(a + _SLICE, least), most_b
        taken = _g(up, 1.0) - 1.0
        for _ in range(_ROUNDS):
            left = room(rows.given(family, W, a, up, b), 1.0) - taken
            if left < 0:
                break
            closer = _range(1.0, left)[1]
            if not closer < b - 1e-3:
                return None
            b = closer
        else:
            return None
        a = up
    return least


def _g(m: float, s: float) -> float:
    return float(m - s * np.log(m))


def _range(s: float, room: float) -> tuple[float, float]:
    """Numbers outside those between which ``g(m) - g(s) <= room``."""
    level = _g(s, s) + room
    ends = []
    for inner, outer in ((s, 1e-300), (s, 2.0 * (level + s * s) + 4.0)):
        for _ in range(200):
            middle = 0.5 * (inner + outer)
            if _g(middle, s) <= level:
                inner = middle
            else:
                outer = middle
        ends.append(outer)
    return ends[0], ends[1]


def prove(
    family: Any, dims: list, weights: Any, theta: npt.NDArray
) -> tuple[npt.NDArray, float | None]:
    """``(theta, short_by)`` for the Gaussian copula ``family`` of three or
    more series fitted to ``dims``, its margins held: the correlations, moved
    to the top of their peak, and the most that the log-likelihood there can be
    below its highest value, or ``None`` where that is not proven."""
    weights = np.asarray(weights, dtype=float)
    theta = np.asarray(theta, dtype=float)
    rows = Rows(dims, weights)
    if not (rows.known and rows.regular() and np.isfinite(theta).all()):
        return theta, None
    D = family.n_axes
    alone = family.n_corr == 1
    W = rows.W
    if alone:
        # (the mean over every order of the series, which changes no value)
        off = (W.sum() - np.trace(W)) / (D * (D - 1))
        W = np.full((D, D), off)
        np.fill_diagonal(W, np.trace(rows.W) / D)
    basis = []
    for some in [family.pairs] if alone else [[p] for p in family.pairs]:
        E = np.zeros((D, D))
        for i, j in some:
            E[i, j] = E[j, i] = 1.0
        basis.append(E)
    B = np.array(basis)
    level = 0.5 * rows.N * float(np.trace(W))
    unknown = False

    def censored(r: npt.NDArray) -> float:
        """The log-likelihood of the rows not observed in every series."""
        nonlocal unknown
        if not rows.n.size:
            return 0.0
        known = np.ones(rows.n.size, dtype=bool)
        out = float(rows.n @ family._rows_loglik(r, rows.rows, known))
        unknown = unknown or not (known.all() and np.isfinite(out))
        return out

    def matrix(r: npt.NDArray) -> npt.NDArray:
        return np.eye(D) + np.tensordot(r, B, axes=1)

    def fun(r: npt.NDArray) -> tuple[float, npt.NDArray]:
        P = np.linalg.inv(matrix(r))
        Q = P @ W @ P
        value = np.linalg.slogdet(P)[1] - np.sum(P * W)
        slope = 0.5 * rows.N * np.einsum("aij,ij->a", B, Q - P)
        steps = _STEP * np.eye(r.size)
        slope = slope + np.array(
            [censored(r + h) - censored(r - h) for h in steps]
        ) / (2.0 * _STEP)
        return 0.5 * rows.N * float(value) + level + censored(r), slope

    def information(r: npt.NDArray) -> npt.NDArray:
        P = np.linalg.inv(matrix(r))
        PB, QB = P @ B, P @ W @ P @ B
        cross = np.einsum("aij,bji->ab", PB, QB)
        out = cross + cross.T - np.einsum("aij,bji->ab", PB, PB)
        out = 0.5 * rows.N * out
        h = _WIDE_STEP * np.eye(r.size)
        for a in range(r.size):
            for b in range(a + 1):
                second = (
                    censored(r + h[a] + h[b])
                    - censored(r + h[a] - h[b])
                    - censored(r - h[a] + h[b])
                    + censored(r - h[a] - h[b])
                ) / (4.0 * _WIDE_STEP**2)
                out[a, b] -= second
                if a != b:
                    out[b, a] -= second
        return out

    def shares(r: npt.NDArray) -> npt.NDArray | None:
        S = matrix(r)
        if not np.all(np.isfinite(S)) or np.linalg.eigvalsh(S)[0] < 1e-8:
            return None
        return np.asarray(eigh(W, S, eigvals_only=True))

    if shares(theta) is None:
        return theta, None
    with np.errstate(all="ignore"):
        P = np.linalg.inv(matrix(theta))
        value = np.linalg.slogdet(P)[1] - np.sum(P * W)
        here = 0.5 * rows.N * float(value) + level + censored(theta)
        least = None if unknown else within(family, rows, W, here)
        if least is None:
            return theta, None

        def inside(r: npt.NDArray) -> bool:
            m = shares(r)
            return m is not None and bool(m[0] >= least)

        found = maximum_proof.prove(fun, information, theta, inside)
    if unknown or not found.holds:
        return theta, None
    return found.at, found.short_by
