"""An upper bound for the best L at each shape, whatever the search did.

At a fixed shape L is concave in (beta, c). So at any point x_j it lies below
its tangent plane L_j + g_j.(x - x_j), and its highest value is at most
max over x of min over j of those planes. That is a linear programme; its dual
is the least of sum lam_j (L_j - g_j.x_j) over lam >= 0 with sum lam = 1 and
sum lam_j g_j = 0, whose corners have at most three lam_j above 0. The planes
are taken at the point found and at three points around it.
"""
import numpy as np

from concave import split, value


def _dual(Ls, gs, xs):
    """The LP's value from planes (Ls, gs, xs) of shapes (n, J), (n, J, 2),
    (n, J, 2): the least over the corners of the dual."""
    n, J = Ls.shape
    a = Ls - (gs * xs).sum(-1)  # the planes' values at x = 0
    out = np.full(n, np.inf)
    from itertools import combinations

    for tri in combinations(range(J), 3):
        G = gs[:, tri, :]  # (n, 3, 2)
        # lam with sum 1 and sum lam g = 0: three equations, three unknowns
        M = np.concatenate([np.ones((n, 1, 3)), np.transpose(G, (0, 2, 1))], 1)
        rhs = np.zeros((n, 3))
        rhs[:, 0] = 1.0
        ok = np.abs(np.linalg.det(M)) > 1e-300
        lam = np.full((n, 3), -1.0)
        lam[ok] = np.linalg.solve(M[ok], rhs[ok][..., None])[..., 0]
        good = ok & (lam >= 0).all(1)
        v = (lam * a[:, tri]).sum(1)
        out = np.where(good, np.minimum(out, v), out)
    for pair in combinations(range(J), 2):
        g1, g2 = gs[:, pair[0]], gs[:, pair[1]]
        # lam g1 + (1 - lam) g2 = 0, the two opposite
        d = g1 - g2
        lam = -(g2 * d).sum(1) / np.maximum((d * d).sum(1), 1e-300)
        resid = np.abs(lam[:, None] * g1 + (1 - lam[:, None]) * g2).max(1)
        good = (lam >= 0) & (lam <= 1) & (resid <= 1e-12 * (np.abs(g1) + np.abs(g2)).max(1))
        v = lam * a[:, pair[0]] + (1 - lam) * a[:, pair[1]]
        out = np.where(good, np.minimum(out, v), out)
    return out


def upper(law, rows, beta, c, delta=1e-4):
    """An upper bound for the best L at each shape of ``law``, from planes at
    (beta, c) and around it. Infinite where the planes don't enclose a peak."""
    parts = split(rows)
    L0, g0, H0 = value(law, parts, beta, c, True)
    n = len(beta)
    # directions in which -H is about the identity
    A = -H0
    ok = np.isfinite(A).all((1, 2)) & (A[:, 0, 0] > 0) & (A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] ** 2 > 0)
    A = np.where(ok[:, None, None], A, np.eye(2) * np.array([1 / beta**2, 1 / (1 + np.abs(c)) ** 2]).T[:, :, None] * 1e6)
    Lc = np.linalg.cholesky(A)
    best = np.full(n, np.inf)
    for d in (delta, 30 * delta, 1e3 * delta):
        xs, Ls, gs = [np.stack([beta, c], 1)], [L0], [g0]
        for ang in (0.0, 2.0944, 4.18879):
            v = np.array([np.cos(ang), np.sin(ang)]) * d
            step = np.linalg.solve(np.transpose(Lc, (0, 2, 1)), np.broadcast_to(v, (n, 2))[..., None])[..., 0]
            x = np.stack([beta, c], 1) + step
            x[:, 0] = np.maximum(x[:, 0], beta * 0.5)
            Lj, gj, _ = value(law, parts, x[:, 0], x[:, 1], True)
            xs.append(x), Ls.append(Lj), gs.append(gj)
        Ls, gs, xs = np.stack(Ls, 1), np.stack(gs, 1), np.stack(xs, 1)
        bad = ~np.isfinite(Ls).all(1) | ~np.isfinite(gs).all((1, 2))
        u = _dual(np.where(np.isfinite(Ls), Ls, 0), np.where(np.isfinite(gs), gs, 0), xs)
        best = np.minimum(best, np.where(bad, np.inf, u))
    return best, L0
