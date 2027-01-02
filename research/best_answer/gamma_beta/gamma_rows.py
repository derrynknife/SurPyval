import numpy as np
from scipy.special import psi, polygamma
from scipy.optimize import linprog

GL = np.polynomial.legendre.leggauss(10)


def moments(k, n=1500):
    """edges e (t=log(x/k)); cumulative left/right integrals of f*(1,q1..q5), centred, total zero"""
    sd = np.sqrt(polygamma(1, k))
    base = psi(k) - np.log(k)
    lo = -max(60 / k, 14 / np.sqrt(k))
    hi = np.log1p(14 / np.sqrt(k) + 90 / k)
    e = np.unique(
        np.concatenate(
            [
                np.linspace(lo, hi, n),
                np.linspace(max(lo, -6 * sd), min(hi, 6 * sd), n),
            ]
        )
    )
    x, wt = GL
    a, b = e[:-1, None], e[1:, None]
    t = (a + b) / 2 + (b - a) / 2 * x
    q = (b - a) / 2 * wt
    U = np.expm1(t)
    D = U - t
    s = np.abs(t) < 1e-2
    D = np.where(
        s, t * t / 2 * (1 + t / 3 * (1 + t / 4 * (1 + t / 5 * (1 + t / 6)))), D
    )
    f = np.exp(-k * D) * q
    Z = f.sum()
    r = 1 / (k * (1 - np.exp(lo)))
    m0 = np.exp(-k * (np.expm1(lo) - lo)) * r
    Z += m0
    f = f / Z
    m0 /= Z
    w0 = lo - r
    u0 = np.expm1(lo)
    tri = polygamma(1, k)
    q1 = t - base
    g = [1 + 0 * t, q1, U, q1 * q1 - tri, q1 * U - 1 / k, U * U - 1 / k]
    P = [np.sum(f * v, 1) for v in g]
    a0 = w0 - base
    T = [
        m0,
        m0 * a0,
        m0 * u0,
        m0 * (a0 * a0 + r * r - tri),
        m0 * (a0 * u0 - 1 / k),
        m0 * (u0 * u0 - 1 / k),
    ]
    L = np.array(
        [np.concatenate([[y], y + np.cumsum(p)]) for p, y in zip(P, T)]
    )
    R = np.array([np.concatenate([np.cumsum(p[::-1])[::-1], [0]]) for p in P])
    return e, L, R


def table(k, kinds, m=150, reach=8.0, ni=4):
    """rows' (L_k, L_th, H_kk, H_kth, H_thth)"""
    e, L, R = moments(k)
    sd = np.sqrt(polygamma(1, k))
    base = psi(k) - np.log(k)
    tri = polygamma(1, k)
    lo = max(e[0] * 0.7, -max(40 / k, reach * sd))
    hi = min(e[-1] * 0.9, np.log1p(reach / np.sqrt(k) + 30 / k))
    tg = np.unique(
        np.concatenate(
            [
                np.linspace(lo, hi, m),
                np.linspace(max(lo, -3 * sd), min(hi, 3 * sd), m),
            ]
        )
    )
    idx = np.unique(np.searchsorted(e, tg))
    out = []
    lab = []

    def add(p, S, l):
        E = S[1:] / p
        out.append(
            np.array(
                [
                    E[0],
                    -k * E[1],
                    E[2] - E[0] ** 2,
                    -k * (E[3] - E[0] * E[1]),
                    k * k * (E[4] - E[1] ** 2) - k * E[1],
                ]
            ).T
        )
        lab.extend(l)

    y = e[idx]
    med = np.searchsorted(-R[0], -0.5)
    if "e" in kinds:
        out.append(
            np.array(
                [
                    y - base,
                    -k * np.expm1(y),
                    0 * y - tri,
                    0 * y + 1,
                    -k * np.exp(y),
                ]
            ).T
        )
        lab += [("e", v) for v in y]
    if "r" in kinds:
        add(
            R[0][idx],
            np.where(idx < med, -L[:, idx], R[:, idx]),
            [("r", v) for v in y],
        )
    if "l" in kinds:
        add(
            L[0][idx],
            np.where(idx < med, L[:, idx], -R[:, idx]),
            [("l", v) for v in y],
        )
    if "i" in kinds:
        j = idx[::ni]
        I, J = np.triu_indices(len(j), 1)
        I = j[I]
        J = j[J]
        up = I > med
        S = np.where(up, R[:, I] - R[:, J], L[:, J] - L[:, I])
        add(S[0], S, [("i", e[a], e[b]) for a, b in zip(I, J)])
    return np.vstack(out), lab


def scaled(k, A):
    """theta by 1/sqrt k; ridge (1,1/k) by c"""
    c = polygamma(1, k) - 1 / k
    s = np.sqrt(c)
    return np.array(
        [
            A[:, 1] / np.sqrt(k),
            (A[:, 0] + A[:, 1] / k) / s,
            A[:, 4] / k,
            (A[:, 3] + A[:, 4] / k) / np.sqrt(k) / s,
            (A[:, 2] + 2 * A[:, 3] / k + A[:, 4] / k**2) / c,
        ]
    ).T
