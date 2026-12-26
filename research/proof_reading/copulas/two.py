"""Two series, margins held: the proofs against likelihoods and a search
written here. python two.py FAMILY SEED COUNT (seeds chosen first)."""

import sys, time, warnings
import numpy as np
from scipy.special import ndtr, ndtri
import surpyval.multivariate as M
from surpyval.multivariate.parametric.copula import (
    _proof as P,
    _existence as X,
)

warnings.simplefilter("ignore")
np.seterr(all="ignore")
L = np.longdouble


def clay(t, u, v):
    x, y = -np.log(u), -np.log(v)
    m = np.maximum(x, y)
    lE = t * m + np.log1p(np.exp(-t * abs(x - y)) - np.exp(-t * m))
    if t < 1e-7:
        return u * v, v, np.ones_like(u * v)
    return (
        np.exp(-lE / t),
        np.exp((1 + t) * x - (1 + 1 / t) * lE),
        np.exp(np.log1p(t) + (1 + t) * (x + y) - (2 + 1 / t) * lE),
    )


def gumb(t, u, v):
    x, y = -np.log(u), -np.log(v)
    m, n = np.maximum(x, y), np.minimum(x, y)
    lA = np.log(m) + np.log1p((n / m) ** t) / t
    A = np.exp(lA)
    return (
        np.exp(-A),
        np.exp(x - A + (1 - t) * lA + (t - 1) * np.log(x)),
        np.exp(
            x
            + y
            - A
            + (t - 1) * (np.log(x) + np.log(y))
            + (1 - 2 * t) * lA
            + np.log(t - 1 + A)
        ),
    )


def joe(t, u, v):
    a, b = 1 - u, 1 - v
    m, n = np.maximum(a, b), np.minimum(a, b)
    lS = t * np.log(m) + np.log1p((n / m) ** t - n**t)
    return (
        -np.expm1(lS / t),
        np.exp((t - 1) * np.log(a) + np.log1p(-(b**t)) + (1 / t - 1) * lS),
        np.exp(
            (1 / t - 2) * lS
            + (t - 1) * (np.log(a) + np.log(b))
            + np.log(t - 1 + np.exp(lS))
        ),
    )


def frankp(t, u, v):
    if t < 1e-7:
        return u * v, v, np.ones_like(u * v)
    m = np.minimum(u, v)
    n = np.maximum(u, v)
    r = (
        np.exp(-t * (n - m)) - np.exp(-t * n) - np.exp(-t * (1 - m))
    )  # Delta/e^{-tm}-1
    D = np.exp(-t * m) * (1 + r)
    G = -np.expm1(-t)
    C = m - (np.log1p(r) - np.log(G)) / t
    return (
        C,
        np.exp(-t * u) * -np.expm1(-t * v) / D,
        t * G * np.exp(-t * (u + v)) / D**2,
    )


def frank(t, u, v):
    if t >= 0:
        return frankp(t, u, v)
    C, h, c = frankp(-t, 1 - u, v)
    return v - C, h, c


def amh(t, u, v):
    m = (1 - u) * (1 - v)
    D = 1 - t * m
    return (
        u * v / D,
        v * (1 - t * (1 - v)) / D**2,
        (1 - t) / D**2 + 2 * t * u * v / D**3,
    )


gx, gw = np.polynomial.legendre.leggauss(120)
NEEDC = True


def gau(t, u, v):
    t = float(t)
    a, b = ndtri(np.asarray(u, float)), ndtri(np.asarray(v, float))
    e = 1 - t * t
    s = np.arcsin(t)
    q = s * (gx + 1) / 2
    f = 0
    if NEEDC:
        for k in range(gx.size):
            f = f + gw[k] * np.exp(
                -(a * a + b * b - 2 * a * b * np.sin(q[k]))
                / (2 * np.cos(q[k]) ** 2)
            )
    C = np.asarray(u, float) * np.asarray(v, float) + f * s / 2 / (2 * np.pi)
    return (
        C,
        ndtr((b - t * a) / np.sqrt(e)),
        np.exp(
            -0.5 * np.log(e)
            - (t * t * (a * a + b * b) - 2 * t * a * b) / (2 * e)
        ),
    )


F = {
    "Clayton": clay,
    "Gumbel": gumb,
    "Joe": joe,
    "Frank": frank,
    "AMH": amh,
    "Gaussian": gau,
}


def side(name, t, R):
    """log-likelihood; R rows (lu,hu,lv,hv,n), equal ends: seen"""
    f = F[name]
    T = L(t)
    tot = 0.0
    lu, hu, lv, hv, n = (R[:, k].astype(L) for k in range(5))
    su, sv = lu == hu, lv == hv

    def C(u, v):
        g = (u <= 0) | (v <= 0)
        U = np.where(g | (u >= 1), L(0.5), u)
        V = np.where(g | (v >= 1), L(0.5), v)
        c = f(T, U, V)[0]
        c = np.where(u >= 1, v, np.where(v >= 1, u, c))
        return np.where(g, 0, c)

    def H(v, u):
        global NEEDC
        NEEDC = False
        try:
            return H_(v, u)
        finally:
            NEEDC = True

    def H_(v, u):  # P(V<=v|u)
        g = (v <= 0) | (v >= 1)
        V = np.where(g, L(0.5), v)
        return np.where(v <= 0, 0, np.where(v >= 1, 1, f(T, u, V)[1]))

    p = np.zeros(len(R), dtype=L)
    k = su & sv
    global NEEDC
    NEEDC = False
    if k.any():
        p[k] = f(T, lu[k], lv[k])[2]
    NEEDC = True
    k = su & ~sv
    if k.any():
        p[k] = H(hv[k], lu[k]) - H(lv[k], lu[k])
    k = ~su & sv
    if k.any():
        p[k] = H(hu[k], lv[k]) - H(lu[k], lv[k])
    k = ~su & ~sv
    if k.any():
        p[k] = (
            C(hu[k], hv[k])
            - C(lu[k], hv[k])
            - C(hu[k], lv[k])
            + C(lu[k], lv[k])
        )
    return float(np.sum(n * np.log(p)))


def grid(name):
    if name == "AMH":
        return np.linspace(-1, 1, 401)
    if name == "Gaussian":
        return np.tanh(np.linspace(-4.5, 4.5, 361))
    g = np.r_[0, np.geomspace(1e-4, 120, 360)]
    if name == "Frank":
        return np.unique(np.r_[-g, g])
    return g + (name in ("Gumbel", "Joe"))


def best(name, R):
    g = grid(name)
    y = np.array([side(name, t, R) for t in g])
    y[~np.isfinite(y)] = -np.inf
    out = []
    for k in np.argsort(-y)[:3]:
        a, b = g[max(k - 1, 0)], g[min(k + 1, g.size - 1)]
        for _ in range(9):
            z = np.linspace(a, b, 9)
            w = np.array([side(name, t, R) for t in z])
            w[~np.isfinite(w)] = -np.inf
            j = int(np.argmax(w))
            a, b = z[max(j - 1, 0)], z[min(j + 1, 8)]
        out.append((w[j], z[j]))
    return max(out), g, y


def dims(R):
    d = []
    for k in (0, 2):
        lo, hi = R[:, k], R[:, k + 1]
        ex = lo == hi
        c = np.where(ex, 0, np.where(lo <= 0, -1, np.where(hi >= 1, 1, 2)))
        u = np.where(c == 1, lo, hi)
        d.append(
            dict(
                c=c,
                u=u,
                ulo=np.where(c == 2, lo, u),
                uhi=np.where(c == 2, hi, u),
                ul=0 * u,
                ur=0 * u + 1,
                has_trunc=False,
                logf=0 * u,
            )
        )
    return d


def sample(rng, name):
    n = int(rng.choice([1, 2, 3, 4, 6, 10, 25]))
    mode = rng.integers(4)
    z = rng.standard_normal((n, 2))
    r = rng.uniform(-0.95, 0.95)
    z[:, 1] = r * z[:, 0] + np.sqrt(1 - r * r) * z[:, 1]
    U = ndtr(z)
    if mode == 1:
        U = np.clip(np.round(U, 1), 0.1, 0.9)
    if mode == 2:
        U = np.clip(np.round(U * 4) / 4, 0.25, 0.75)
    if mode == 3:
        U = ndtr(2.5 * z) * (1 - 2e-6) + 1e-6
    R = np.empty((n, 5))
    R[:, 4] = rng.choice([1, 1, 1, 2, 5], n)
    cens = rng.choice([0, 0.3, 0.7])
    for i in range(n):
        for k in (0, 1):
            u = U[i, k]
            q = rng.random() < cens
            kind = rng.integers(3)
            if not q:
                e = (u, u)
            elif kind == 0:
                e = (u, 1.0)
            elif kind == 1:
                e = (0.0, u)
            else:
                w = u + (1 - u) * rng.uniform(0.1, 0.9)
                w = round(w, 2) if mode in (1, 2) else w
                w = max(w, u + 0.01) if u < 0.98 else (1 + u) / 2
                e = (u, w)
            R[i, 2 * k : 2 * k + 2] = e
    return R


def power(R, sign):
    """Theorem 1: None if ruled out, else S, by this file's own reading"""
    S = 0
    for lu, hu, lv, hv, n in R:
        if sign < 0:
            lv, hv = 1 - hv, 1 - lv
        lo, hi = max(lu, lv), min(hu, hv)
        s = (lu == hu) + (lv == hv)
        if lo > hi + 1e-12:
            return None
        if s == 2:
            S += n
        elif s == 0 and hi - lo <= 1e-12:
            S -= n
    return S


def main(name, seed, count):
    fam = getattr(M, name)
    rng = np.random.default_rng([seed, sorted(F).index(name)])
    st = dict(n=0, proven=0, no=0, moved=0, exT=0, exN=0)
    t0 = time.time()
    for it in range(count):
        if time.time() - t0 > BUDGET:
            break
        R = sample(rng, name)
        d = dims(R)
        w = R[:, 4]
        (top, at), g, y = best(name, R)
        st["n"] += 1
        if not np.isfinite(top):
            continue
        way = P.runs_off(fam, d, w)
        ex = X._ends(fam, d, w, float(at))
        S = [
            power(R, s)
            for s in ((1, -1) if name in ("Frank", "Gaussian") else (1,))
        ]
        unb = any(s is not None and s > 0 for s in S)
        if name != "AMH":
            if ex.exists is True and unb:
                print("EXISTS-BUT-UNBOUNDED", name, R.tolist(), S)
            if ex.exists is False and all(s is None or s < 0 for s in S):
                print("NONE-BUT-EXISTS", name, R.tolist(), S)
            if ex.exists is False and not unb:
                edge = max(y[0], y[-1])
                if top > edge + 1e-7 and 1 < np.argmax(y) < len(y) - 2:
                    print("NONE-BUT-PEAK", name, R.tolist(), top, at, edge)
        st["exT"] += ex.exists is True
        st["exN"] += ex.exists is None
        if way:
            st["no"] += 1
            continue
        for drop in (0, 1.5e-6, 1e-5, 1e-3):
            t = at
            if drop:
                # a place lower by about that much
                s = rng.choice([-1, 1])
                a = 0.0
                b = None
                for e in np.geomspace(1e-7, 30, 60):
                    z = (
                        at + s * e
                        if name not in ("Gaussian", "AMH")
                        else at + s * min(e, 1) * (1 - abs(at))
                    )
                    if z < g[0] or z > g[-1]:
                        break
                    if side(name, z, R) < top - drop:
                        b = z
                        break
                if b is None:
                    continue
                a = at
                for _ in range(40):
                    c = (a + b) / 2
                    if side(name, c, R) < top - drop:
                        b = c
                    else:
                        a = c
                t = b
                st["moved"] += 1
            pr = P.prove(fam, d, w, float(t))
            if pr is None or pr.short_by is None:
                continue
            if not drop:
                st["proven"] += 1
            v = side(name, pr.theta, R)
            if top > v + pr.short_by + 2e-9 * (1 + abs(top)):
                print(
                    "FALSE",
                    name,
                    "drop",
                    drop,
                    R.tolist(),
                    "top",
                    top,
                    at,
                    "said",
                    pr,
                    v,
                )
            if abs(pr.short_by) > 1e-6 * (1 + 1e-9):
                print("WIDE", pr)
    print(name, seed, st, round(time.time() - t0, 1), "s")


BUDGET = float(sys.argv[4]) if len(sys.argv) > 4 else 50
if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
