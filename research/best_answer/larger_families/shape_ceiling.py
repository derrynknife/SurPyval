"""A ceiling over the GeneralizedGamma's shapes with censored rows, without
windows (README, section 2b).

For k in [k1, k2] on one branch, with U the upper bound at a shape
(ceiling_inner.py):

    Lam(k) <= U(k1) + N (h(k) - h(k1))      (the first bound)
    Lam(k) <= U(k2) + N (ht(k) - ht(k2))    (the second)

and for k <= k1, Lam(k) <= U(k1) - N ht(k1). Both bounds are taken at once,
where they cross. Shapes above K (|Q| < 1/sqrt K) have no ceiling here.
"""
import numpy as np

from ceiling_inner import upper
from concave import LogGamma, best, mirror
from limits import cut_above
from shape_bounds import h, h_tilde


def _at(R, ks, warm=None):
    """Found value (below) and bound (above) at the shapes ks."""
    starts = []
    m = cut_above(R)
    if np.isfinite(m[0]):  # where a small shape is near the cut-off law
        starts.append((m[2] / ks, m[2] / ks * m[1]))
    if warm is not None:
        starts.append(warm)
    L, b, c = best(LogGamma(ks), R, starts=starts)
    U, _ = upper(LogGamma(ks), R, b, c)
    return L, np.maximum(U, L), b, c


def _cell(N, k1, k2, U1, U2):
    """The higher of the two bounds' lower envelope on [k1, k2]."""
    f = lambda k: U1 + N * (h(k) - h(k1))
    g = lambda k: U2 + N * (h_tilde(k) - h_tilde(k2))
    lo, hi = np.log(k1), np.log(k2)
    if f(k1) >= g(k1):
        return g(k1)
    if f(k2) <= g(k2):
        return f(k2)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(np.exp(mid)) < g(np.exp(mid)) else (lo, mid)
    return f(np.exp(hi))


def ceiling(rows, target, k_lo=1e-3, K=1e4, budget=4000, start=48):
    """For each branch: whether every shape in (0, K] is proven below
    ``target`` (True), some member found at or above it (False), or neither
    within ``budget`` shapes (None); and the shapes used."""
    out = {}
    N = float(np.sum(rows[2]))
    for sign in (1, -1):
        R = rows if sign > 0 else mirror(rows)
        ks = np.exp(np.linspace(np.log(k_lo), np.log(K), start))
        L, U, b, c = _at(R, ks)
        used = len(ks)
        verdict = None
        while used < budget:
            if L.max() >= target:
                verdict = False
                break
            tail = U[0] - N * h_tilde(ks[0])
            cells = np.array([_cell(N, ks[i], ks[i + 1], U[i], U[i + 1]) for i in range(len(ks) - 1)])
            high = np.flatnonzero(cells >= target)
            if tail >= target:
                verdict = "tail"
                break
            if not len(high):
                verdict = True
                break
            new = np.sqrt(ks[high] * ks[high + 1])
            if (np.diff(np.log(ks))[high] < 1e-12).any():
                break
            nL, nU, nb, nc = _at(R, new, warm=(b[high], c[high] * 1.0))
            used += len(new)
            ks, L, U, b, c = (np.r_[a, v] for a, v in ((ks, new), (L, nL), (U, nU), (b, nb), (c, nc)))
            o = np.argsort(ks)
            ks, L, U, b, c = ks[o], L[o], U[o], b[o], c[o]
        out[sign] = (verdict, used, float(L.max()))
    return out
