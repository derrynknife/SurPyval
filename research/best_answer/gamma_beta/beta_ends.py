"""The Beta: the largest eigenvalue (scaled by a and b) of the excess of the
covariance of (log x, log(1 - x)) given x < c, x > c or a range, over that of the
whole law plus the end terms of README.md. Not above 0 for any row."""

import numpy as np
from scipy.special import polygamma, psi


def tab(a, b, n=3000, m=140):
    s = a + b
    y0 = np.log(a / b)
    sd = np.sqrt(polygamma(1, a) + polygamma(1, b))
    e = np.unique(
        np.concatenate(
            [
                np.linspace(y0 - 45 / a - 10 * sd, y0 + 45 / b + 10 * sd, n),
                np.linspace(y0 - 7 * sd, y0 + 7 * sd, n),
            ]
        )
    )
    x, w = np.polynomial.legendre.leggauss(8)
    A, B = e[:-1, None], e[1:, None]
    t = (A + B) / 2 + (B - A) / 2 * x
    q = (B - A) / 2 * w
    lx = -np.logaddexp(0, -t)
    l1 = -np.logaddexp(0, t)
    lf = a * lx + b * l1
    f = np.exp(lf - lf.max()) * q
    f /= f.sum()
    C = np.array(
        [
            [polygamma(1, a) - polygamma(1, s), -polygamma(1, s)],
            [-polygamma(1, s), polygamma(1, b) - polygamma(1, s)],
        ]
    )
    p = lx - (psi(a) - psi(s))
    r = l1 - (psi(b) - psi(s))
    P = np.array(
        [
            np.sum(f * g, 1)
            for g in (
                1 + 0 * t,
                p,
                r,
                p * p - C[0, 0],
                p * r - C[0, 1],
                r * r - C[1, 1],
            )
        ]
    )
    L = np.concatenate([np.zeros((6, 1)), np.cumsum(P, 1)], 1)
    R = np.concatenate(
        [np.cumsum(P[:, ::-1], 1)[:, ::-1], np.zeros((6, 1))], 1
    )
    idx = np.unique(
        np.searchsorted(
            e,
            np.concatenate(
                [
                    np.linspace(e[0], e[-1], m),
                    np.linspace(y0 - 5 * sd, y0 + 5 * sd, m),
                ]
            ),
        )
    )
    idx = idx[idx < len(e)]
    return e, L, R, idx, C, y0


def H(S):
    ok = S[0] > 1e-200
    E = S[:, ok] / S[0, ok]
    return ok, np.array(
        [
            [E[3] - E[1] ** 2, E[4] - E[1] * E[2]],
            [E[4] - E[1] * E[2], E[5] - E[2] ** 2],
        ]
    ).transpose(2, 0, 1)


v = (0.05, 0.3, 1, 3, 10, 100, 1000)
for a in v:
    for b in v:
        e, L, R, idx, C, y0 = tab(a, b)
        out = []
        Q = np.array([1 / a, 1 / b])
        med = np.searchsorted(L[0], 0.5)
        SL = np.where(
            idx < med, L[:, idx], np.concatenate([1 - R[:1, idx], -R[1:, idx]])
        )
        SR = np.where(
            idx > med, R[:, idx], np.concatenate([1 - L[:1, idx], -L[1:, idx]])
        )
        I, J = np.triu_indices(len(idx), 1)
        I = idx[I]
        J = idx[J]
        up = L[0][I] > 0.5
        SI = np.where(up, R[:, I] - R[:, J], L[:, J] - L[:, I])
        for S, d in ((SL, [1, 0]), (SR, [0, 1]), (SI, [1, 1])):
            ok, h = H(S)
            # scaled by a,b ; largest eigenvalue of h/(QQ) - diag(d); and of h alone vs identity
            G = h / np.outer(Q, Q) - np.diag(d)
            out.append(np.linalg.eigvalsh(G)[:, 1].max())
        print(a, b, np.round(out, 5), flush=True)
