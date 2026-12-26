"""Gaussian of three series, some rows with one series censored, margins held:
prove at a peak found here, and at places moved off it."""

import sys, time, warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr, ndtri, log_ndtr
from surpyval.multivariate.parametric.copula import (
    _proof_gaussian as G,
    elliptical_nd as E,
)

warnings.simplefilter("ignore")
np.seterr(all="ignore")
fam = E.EllipticalCopulaND("Gaussian", 3, "unstructured")


def mat(r):
    return np.array([[1, r[0], r[1]], [r[0], 1, r[2]], [r[1], r[2], 1.0]])


def nll(r, z, c, n):
    R = mat(r)
    w = np.linalg.eigvalsh(R)
    if w[0] <= 1e-10:
        return np.inf
    tot = 0
    for k in (-1, 0, 1, 2):
        m = (c == 0).all(1) if k < 0 else c[:, k] != 0
        if not m.any():
            continue
        S = [j for j in range(3) if j != k]
        q = z[m][:, S]
        A = R[np.ix_(S, S)]
        I = np.linalg.inv(A)
        l = -0.5 * np.linalg.slogdet(A)[1] - 0.5 * np.einsum(
            "ij,jk,ik->i", q, I - np.eye(len(S)), q
        )
        if k >= 0:
            b = I @ R[S, k]
            mu = q @ b
            s = np.sqrt(1 - R[k, S] @ b)
            l = l + log_ndtr(
                np.where(c[m, k] == 1, -1, 1) * (z[m, k] - mu) / s
            )
        tot += l @ n[m]
    return -tot


rng = np.random.default_rng([int(sys.argv[1]), 3])
t0 = time.time()
st = dict(n=0, proven=0, moved=0, movedproven=0, higher=0)
while time.time() - t0 < float(sys.argv[2]):
    N = int(rng.choice([5, 8, 15, 40, 120]))
    Q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    w = rng.dirichlet(np.ones(3) * rng.choice([0.5, 3])) * 3
    A = Q @ np.diag(w) @ Q.T
    A = A / np.sqrt(np.outer(np.diag(A), np.diag(A)))
    z = (
        rng.standard_normal((N, 3))
        @ np.linalg.cholesky(A + 1e-9 * np.eye(3)).T
    )
    if rng.random() < 0.2:
        z *= rng.choice([0.5, 1.6])
    z = np.clip(z, -5, 5)
    c = np.zeros((N, 3), int)
    for i in np.flatnonzero(rng.random(N) < rng.choice([0, 0.1, 0.3])):
        c[i, rng.integers(3)] = rng.choice([-1, 1])
    n = rng.choice([1.0, 1, 2], N)
    st["n"] += 1
    u = ndtr(z)
    z = ndtri(u)
    f = lambda r: nll(r, z, c, n)
    best = None
    for s in range(8):
        r0 = (
            A[[0, 0, 1], [1, 2, 2]] * rng.uniform(0, 1)
            if s < 2
            else (
                mat(np.zeros(3))[[0, 0, 1], [1, 2, 2]]
                if s == 2
                else rng.uniform(-0.6, 0.6, 3)
            )
        )
        if not np.isfinite(f(r0)):
            continue
        o = minimize(
            f,
            r0,
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000),
        )
        if best is None or o.fun < best.fun:
            best = o
    o = minimize(
        f, best.x, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13)
    )
    best = o if o.fun < best.fun else best
    d = [
        dict(
            c=c[:, k],
            u=u[:, k],
            ulo=u[:, k],
            uhi=u[:, k],
            ul=0 * u[:, k],
            ur=0 * u[:, k] + 1,
            has_trunc=False,
            logf=0 * u[:, k],
        )
        for k in range(3)
    ]
    for drop in (0, 2e-6, 1e-3):
        r = best.x
        if drop:
            v = rng.standard_normal(3)
            a, b = 0.0, 1e-6
            while f(best.x + b * v) < best.fun + drop:
                b *= 2
            for _ in range(50):
                m = (a + b) / 2
                if f(best.x + m * v) < best.fun + drop:
                    a = m
                else:
                    b = m
            r = best.x + b * v
            st["moved"] += 1
        th, gap = G.prove(fam, d, n, np.asarray(r))
        if gap is None:
            continue
        st["proven" if not drop else "movedproven"] += 1
        if f(np.asarray(th)) > best.fun + gap + 1e-8 * (1 + abs(best.fun)):
            print(
                "FALSE", drop, N, best.x, best.fun, th, f(np.asarray(th)), gap
            )
print(st, round(time.time() - t0))
