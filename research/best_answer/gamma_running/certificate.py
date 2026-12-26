"""The room left by the best alpha and lambda (README.md), on a grid.

python certificate.py SHAPE [SHAPE ...]. A search, not a proof.
"""

import sys

import numpy as np
from scipy.special import digamma, polygamma
from scipy.optimize import linprog

np.seterr(all="ignore")


def cells(k):
    # fine-grid tail moments in y=log(x), measured from the far end; small-q quantities from the lower part
    w = 1 / np.sqrt(k) if k > 1 else 1 / k
    y = np.linspace(
        np.log(k) - 14 * w - 3 * (k < 1) * w,
        np.log(k + 12 * np.sqrt(k) + 45),
        600001,
    )
    x = np.exp(y)
    dy = y[1] - y[0]
    lf = k * (y - np.log(k)) - (x - k)
    f = np.exp(lf)
    f /= f.sum() * dy
    a = y - digamma(k)
    b = x - k
    low = lambda g: np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2)] * dy
    up = lambda g: low(g[::-1])[::-1]
    out = {}
    F = low(f)
    S = up(f)
    r = [
        up(f * g) / np.maximum(S, 1e-300) for g in (a, b, a * a, a * b, b * b)
    ]
    p1 = polygamma(1, k)
    # differences V_all - V_q via lower part to avoid cancellation:  for F small, int_q g f = -low(g f) for centred g
    cen = [low(f * g) for g in (a, b, a * a - p1, a * b - 1, b * b - k)]
    A = -cen[0] / S
    h = -cen[1] / S
    vyy = -cen[2] / S - A * A
    vxy = -cen[3] / S - A * h
    vxx = -cen[4] / S - h * h  # change of variances
    big = F > 0.5
    A = np.where(big, r[0], A)
    h = np.where(big, r[1], h)
    vyy = np.where(big, r[2] - r[0] ** 2 - p1, vyy)
    vxy = np.where(big, r[3] - r[0] * r[1] - 1, vxy)
    vxx = np.where(big, r[4] - r[1] ** 2 - k, vxx)
    i = np.where((F > 1e-9) & (S > 1e-9))[0]
    i = i[np.linspace(0, len(i) - 1, 400).astype(int)]
    return x[i], A[i], h[i], vyy[i], vxy[i], vxx[i], p1


for k in map(float, sys.argv[1:]):
    q, A, h, vy, vc, vx, p1 = cells(k)
    p0 = digamma(k)
    best = []
    x = np.unique(
        np.r_[
            np.exp(
                np.linspace(
                    (
                        np.log(k)
                        - 12 / np.sqrt(min(k, 1)) / min(1, np.sqrt(k))
                        if k > 1
                        else -40
                    ),
                    np.log(k + 60 * np.sqrt(k) + 60),
                    1500,
                )
            ),
            k,
        ]
    )
    grid = np.r_[
        -3,
        -1,
        0,
        0.5,
        0.8,
        1 + np.linspace(-4, 4, 33) * 0.3 / np.sqrt(k),
        1 + np.array([-8, -5, 5, 8, 14, 30]) / np.sqrt(k),
    ]
    for u in grid:
        s = u / k
        # running: E e - Var = s^2 h - alpha A - l h  -(vy-2 s vc+s^2 vx)   [total part cancels]
        R0 = s * s * h - (vy - 2 * s * vc + s * s * vx)
        K2 = k * k
        A1 = np.c_[
            (np.log(x) - p0) / K2 * k, -(k - x) / K2 * k, np.ones_like(x) / K2
        ]
        b1 = p1 - 2 * s + s * s * x
        sc = h / k
        A2 = np.c_[A / sc / K2 * k, h / sc / K2 * k, 0 * h]
        b2 = R0 / sc
        n1 = 1 / k + x / k
        r = linprog(
            [0, 0, -1],
            A_ub=np.r_[A1 / n1[:, None], A2] * K2,
            b_ub=np.r_[b1 / n1, b2] * K2,
            bounds=[(None, None)] * 3,
        )
        best.append((r.x[2] if r.status == 0 else np.nan, u))
    v = [b[0] for b in best]
    i = int(np.nanargmin(v))
    print(
        k,
        "least slack*k^2 %.4f at s*k=%.3f" % best[i],
        "failed",
        int(np.isnan(v).sum()),
        flush=True,
    )
