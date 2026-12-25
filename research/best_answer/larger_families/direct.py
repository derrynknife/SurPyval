"""A separate search, in SurPyval's parameters and with formulas of its own:
mu, sigma, Q for the GeneralizedGamma, and mu, sigma, Q, P for the
GeneralizedF. It knows nothing of the limits."""
import math

import numpy as np
from scipy import special as sp
from scipy.optimize import minimize


def _sum(R, lf, cdf, sf, z):
    s, e, n = R
    ends = np.r_[s[np.isfinite(s)], e[np.isfinite(e)]]
    if np.abs(z(ends)).max() > 600:
        return -np.inf  # e^z leaves the doubles, and L would be rounding
    x = s == e
    out = (n[x] * lf(s[x])).sum()
    a, b = ~x & np.isfinite(s), ~x & np.isfinite(e)
    F0, S0, F1, S1 = np.zeros(len(s)), np.ones(len(s)), np.ones(len(s)), np.zeros(len(s))
    F0[a], S0[a], F1[b], S1[b] = cdf(s[a]), sf(s[a]), cdf(e[b]), sf(e[b])
    D = np.where(F0 < 0.5, F1 - F0, S0 - S1)[~x]
    return out + (n[~x] * np.log(D)).sum() if (D > 0).all() else -np.inf


def gg(p, R):
    mu, ls, Q = p
    sg = math.exp(ls)
    if abs(Q) < 1e-3:
        f = lambda y: -0.5 * ((y - mu) / sg) ** 2 - ls - 0.9189385332046727
        return _sum(R, f, lambda y: sp.ndtr((y - mu) / sg), lambda y: sp.ndtr(-(y - mu) / sg), lambda y: (y - mu) / sg)
    q = Q**-2.0
    f = lambda y: math.log(abs(Q)) - ls + q * math.log(q) - math.lgamma(q) + q * (Q * (y - mu) / sg - np.exp(Q * (y - mu) / sg))
    P = lambda y: sp.gammainc(q, q * np.exp(np.minimum(Q * (y - mu) / sg, 600)))
    C = lambda y: sp.gammaincc(q, q * np.exp(np.minimum(Q * (y - mu) / sg, 600)))
    w = lambda y: Q * (y - mu) / sg
    return _sum(R, f, P, C, w) if Q > 0 else _sum(R, f, C, P, w)


def gf(p, R):
    mu, ls, Q, lp = p
    sg, P = math.exp(ls), math.exp(lp)
    d = math.sqrt(Q * Q + 2 * P)
    big = Q * Q + 2 * P + abs(Q) * d
    small = (4 * P * P + 2 * P * Q * Q) / big  # Q^2 + 2P - |Q| d
    s1, s2 = (2 / big, 2 / small) if Q > 0 else (2 / small, 2 / big)
    z = lambda y: d * (y - mu) / sg + math.log(s1 / s2)
    lb = float(sp.betaln(s1, s2))
    f = lambda y: math.log(d) - ls + s1 * z(y) - (s1 + s2) * np.logaddexp(0, z(y)) - lb
    def F(y, a=s1, b=s2, t=1.0):
        w = t * z(y)
        return np.where(w < 0, sp.betainc(a, b, sp.expit(w)), 1 - sp.betainc(b, a, sp.expit(-w)))

    return _sum(R, f, F, lambda y: F(y, s2, s1, -1.0), z)


def exact(p, R):
    """L at one point in 60 digits: rounding makes the searches here see
    peaks far out that are not there."""
    import mpmath as mp

    mp.mp.dps = 60
    mu, sg, Q = mp.mpf(float(p[0])), mp.exp(mp.mpf(float(p[1]))), mp.mpf(float(p[2]))
    if len(p) == 3:
        q = 1 / Q**2
        x = lambda y: q * mp.exp(Q * (y - mu) / sg)
        F = lambda y: mp.gammainc(q, 0, x(y), regularized=True)
        S = lambda y: mp.gammainc(q, x(y), mp.inf, regularized=True)
        F, S = (F, S) if Q > 0 else (S, F)
        lf = lambda y: mp.log(abs(Q) / sg) + q * mp.log(x(y)) - x(y) - mp.loggamma(q)
    else:
        P = mp.exp(mp.mpf(float(p[3])))
        d = mp.sqrt(Q * Q + 2 * P)
        a, b = 2 / (Q * Q + 2 * P + Q * d), 2 / (Q * Q + 2 * P - Q * d)
        u = lambda y: 1 / (1 + b / a * mp.exp(-d * (y - mu) / sg))
        v = lambda y: 1 / (1 + a / b * mp.exp(d * (y - mu) / sg))
        F = lambda y: mp.betainc(a, b, 0, u(y), regularized=True)
        S = lambda y: mp.betainc(b, a, 0, v(y), regularized=True)
        lf = lambda y: mp.log(d / sg) + a * mp.log(u(y)) + b * mp.log(v(y)) - mp.log(mp.beta(a, b))
    L = mp.mpf(0)
    for s, e, n in zip(*(w.tolist() for w in R)):
        if s == e:
            t = lf(mp.mpf(s))
        elif s == -math.inf:
            t = mp.log(F(mp.mpf(e)))
        elif e == math.inf:
            t = mp.log(S(mp.mpf(s)))
        else:
            t = mp.log(max(F(mp.mpf(e)) - F(mp.mpf(s)), S(mp.mpf(s)) - S(mp.mpf(e))))
        L += n * t
    return float(L)


def search(f, R, starts, rng):
    ends = np.r_[R[0][np.isfinite(R[0])], R[1][np.isfinite(R[1])]]
    k = 3 if f is gg else 4
    top, at = -np.inf, None
    g = lambda p: -v if np.isfinite(v := f(p, R)) and abs(p[1]) < 12 and abs(p[2]) < 15 and (k == 3 or abs(p[3]) < 9) else 1e10
    for i in range(starts):
        p = [rng.choice(ends) + rng.normal() * 0.3, math.log(max(ends.std(), 0.05)) + rng.normal() * 0.7, rng.normal() * [0.7, 2, 8][i % 3]]
        if k == 4:
            p.append(rng.normal() * 2)
        for _ in range(2):
            r = minimize(g, p, method="Nelder-Mead", options=dict(maxiter=400, xatol=1e-8, fatol=1e-11, adaptive=True))
            p = r.x
        if -r.fun > top:
            top, at = -r.fun, r.x
    return float(top), at
