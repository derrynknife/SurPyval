"""Best location and scale of a law with a log-concave density, for each of
many shapes at once.

Rows are ranges [s, e] of the log age y, with weights: s = e for a failure at a
known age, s = -inf for one found failed, e = inf for one still running. The
law is z = beta y - c with a fixed density g(z) for each shape. By Prekopa the
log-likelihood is concave in (beta, c), so a damped Newton search finds the
best pair, and there is no other peak.
"""
import numpy as np
from scipy import special as sp

np.seterr(all="ignore")
CUT = -30.0  # below this z, e^z is nothing next to 1


def log1mexp(x):
    """log(1 - e^x) for x <= 0."""
    return np.where(x > -0.6931, np.log(-np.expm1(x)), np.log1p(-np.exp(x)))


class LogGamma:
    """z = log G, G ~ Gamma(k): the GeneralizedGamma with Q > 0, k = 1/Q^2."""

    def __init__(self, k):
        self.args = (np.asarray(k, float),)
        self.k = self.args[0][:, None]
        self.mean = sp.digamma(self.k[:, 0])
        self.sd = np.sqrt(sp.polygamma(1, self.k[:, 0]))

    def logf(self, z):
        return self.k * z - np.exp(z) - sp.gammaln(self.k)

    def slope(self, z):  # of log g
        return self.k - np.exp(z)

    def curve(self, z):
        return -np.exp(z)

    def logF(self, z):
        k, x = self.k, np.exp(np.minimum(z, 700))
        far = k * z - sp.gammaln(k + 1)
        low = far + np.log1p(-k / (k + 1) * x)
        F = sp.gammainc(k, x)
        mid = np.where(F < 0.5, np.log(F), np.log1p(-sp.gammaincc(k, x)))
        return np.where(z < CUT, far, np.where(F < 1e-290, low, mid))

    def logS(self, z):
        k, x = self.k, np.exp(np.minimum(z, 700))
        S = sp.gammaincc(k, x)
        far = -x + (k - 1) * z - sp.gammaln(k) + np.log1p((k - 1) / x)
        mid = np.where(S < 1e-290, far, np.log(S))
        return np.where(z < CUT, log1mexp(np.minimum(self.logF(z), -1e-300)), mid)


class LogF:
    """z = log(G1 / G2) with shapes s1 and s2: the GeneralizedF."""

    def __init__(self, s1, s2):
        self.args = (np.asarray(s1, float), np.asarray(s2, float))
        self.a, self.b = (v[:, None] for v in self.args)
        a, b = self.a[:, 0], self.b[:, 0]
        self.mean = sp.digamma(a) - sp.digamma(b)
        self.sd = np.sqrt(sp.polygamma(1, a) + sp.polygamma(1, b))
        self.lb = sp.betaln(self.a, self.b)

    def logf(self, z):
        return self.a * z - (self.a + self.b) * np.logaddexp(0, z) - self.lb

    def slope(self, z):
        return self.a - (self.a + self.b) * sp.expit(z)

    def curve(self, z):
        return -(self.a + self.b) * sp.expit(z) * sp.expit(-z)

    def _tail(self, z, a, b):
        t = a + b
        power = z + np.log(t) < CUT - 5  # the left tail is a plain power there
        powerR = -z + np.log(t) < CUT - 5
        far = a * z - np.log(a) - self.lb
        F = sp.betainc(a, b, sp.expit(z))
        C = sp.betainc(b, a, sp.expit(-z))
        # expit loses the digits of 1 - u where u is next to 1
        own = np.where(z < 5, (F < 0.5) | (z < -5), (z < 15) & (C > 1 - 1e-6))
        mid = np.where(own, np.log(F), np.log1p(-C))
        # below the smallest double: the density over its log-slope
        lf = a * z - t * np.logaddexp(0, z) - self.lb
        deep = lf - np.log(np.maximum(a - t * sp.expit(z), 1e-300))
        top = log1mexp(np.minimum(-b * z - np.log(b) - self.lb, -1e-300))
        out = np.where(powerR, top, np.where(F < 1e-290, deep, mid))
        return np.where(power, far, out)

    def logF(self, z):
        return self._tail(z, self.a, self.b)

    def logS(self, z):
        return self._tail(-z, self.b, self.a)


def mirror(rows):
    """The rows for -y."""
    s, e, n = rows
    return -e, -s, n


def split(rows):
    s, e, n = (np.asarray(v, float) for v in rows)
    x, l, r = s == e, np.isneginf(s) & (s != e), np.isposinf(e) & (s != e)
    i = ~(x | l | r)
    return dict(x=(s[x], n[x]), l=(e[l], n[l]), r=(s[r], n[r]), i=(s[i], e[i], n[i]))


def value(law, parts, beta, c, grad=False):
    """L (on the log-age scale), its gradient and Hessian in (beta, c)."""
    b, c = beta[:, None], c[:, None]
    L = np.zeros(len(beta))
    g = np.zeros((len(beta), 2))
    H = np.zeros((len(beta), 2, 2))

    def add(y, d1, d2, n):
        # z = beta y - c, so dz = (y, -1)
        g[:, 0] += (n * d1 * y).sum(1)
        g[:, 1] -= (n * d1).sum(1)
        H[:, 0, 0] += (n * d2 * y * y).sum(1)
        H[:, 0, 1] -= (n * d2 * y).sum(1)
        H[:, 1, 1] += (n * d2).sum(1)

    y, n = parts["x"]
    if len(y):
        z = b * y - c
        L += (n * law.logf(z)).sum(1) + n.sum() * np.log(beta)
        if grad:
            add(y, law.slope(z), law.curve(z), n)
            g[:, 0] += n.sum() / beta
            H[:, 0, 0] -= n.sum() / beta**2
    y, n = parts["l"]
    if len(y):
        z = b * y - c
        lF = law.logF(z)
        L += (n * lF).sum(1)
        if grad:
            r = np.exp(law.logf(z) - lF)
            add(y, r, r * (law.slope(z) - r), n)
    y, n = parts["r"]
    if len(y):
        z = b * y - c
        lS = law.logS(z)
        L += (n * lS).sum(1)
        if grad:
            r = np.exp(law.logf(z) - lS)
            add(y, -r, -r * (law.slope(z) + r), n)
    y1, y2, n = parts["i"]
    if len(y1):
        z1, z2 = b * y1 - c, b * y2 - c
        F1, F2, S1, S2 = law.logF(z1), law.logF(z2), law.logS(z1), law.logS(z2)
        lD = np.where(
            F1 < S1,
            F2 + log1mexp(np.minimum(F1 - F2, -1e-300)),
            S1 + log1mexp(np.minimum(S2 - S1, -1e-300)),
        )
        L += (n * lD).sum(1)
        if grad:
            r1, r2 = np.exp(law.logf(z1) - lD), np.exp(law.logf(z2) - lD)
            add(y2, r2, r2 * (law.slope(z2) - r2), n)
            add(y1, -r1, -r1 * (law.slope(z1) + r1), n)
            m = n * r1 * r2
            H[:, 0, 0] += (2 * m * y1 * y2).sum(1)
            H[:, 0, 1] -= (m * (y1 + y2)).sum(1)
            H[:, 1, 1] += (2 * m).sum(1)
    H[:, 1, 0] = H[:, 0, 1]
    L = np.where(np.isnan(L), -np.inf, L)
    return (L, g, H) if grad else L


def best(law, rows, steps=200, starts=()):
    """The highest L for each shape, and the (beta, c) that has it."""
    parts = split(rows)
    s, e, n = (np.asarray(v, float) for v in rows)
    ends = np.r_[s[np.isfinite(s)], e[np.isfinite(e)]]
    lo, hi, w = ends.min(), ends.max(), max(np.ptp(ends), 1e-3)
    # the best of some starts, a few of them past the ages for sharp edges
    L = np.full(len(law.sd), -np.inf)
    beta, c = law.sd / w, law.sd / w * ends.mean() - law.mean
    for r in (1.0, 4.0):
        b = law.sd * r / w
        edge = np.log(np.maximum(b * w, 3.0) * 3) / b
        for m in np.unique(np.r_[lo + 0.3 * w, hi - 0.3 * w, ends]):
            for cc in (b * m - law.mean, b * m):
                v = value(law, parts, b, cc)
                up = v > L
                L, beta, c = np.where(up, v, L), np.where(up, b, beta), np.where(up, cc, c)
        for sb, sc_ in starts:  # starts of the caller's own, one a shape
            v = value(law, parts, sb, sc_)
            up = v > L
            L, beta, c = np.where(up, v, L), np.where(up, sb, beta), np.where(up, sc_, c)
        for m in (hi + edge, lo - edge, hi + w, lo - w):
            v = value(law, parts, b, b * m)
            up = v > L
            L, beta, c = np.where(up, v, L), np.where(up, b, beta), np.where(up, b * m, c)
    for _ in range(steps):
        if _ == 0:
            on = np.arange(len(beta))
        sub = type(law)(*(a[on] for a in law.args))
        b0, c0 = beta[on], c[on]
        L0, g, H = value(sub, parts, b0, c0, True)
        # Newton's step doesn't depend on the coordinates, but its rounding
        # does: measure y from where the law's mass is, z = beta (y - y0) - c'
        y0 = (c0 + sub.mean) / b0
        J = np.zeros((len(on), 2, 2))
        J[:, 0, 0], J[:, 1, 0], J[:, 1, 1] = 1.0, y0, 1.0
        gt = np.einsum("nij,ni->nj", J, g)
        Ht = np.einsum("nki,nkl,nlj->nij", J, H, J)
        sc = np.sqrt(np.maximum(-np.stack([Ht[:, 0, 0], Ht[:, 1, 1]], 1), 1e-300))
        A = -Ht / (sc[:, :, None] * sc[:, None, :])
        A = np.where(np.isfinite(A), A, 0) + 1e-15 * np.eye(2)
        det = A[:, 0, 0] * A[:, 1, 1] - A[:, 0, 1] ** 2
        bad = ~(det > 1e-15)  # not concave to rounding: a step uphill instead
        det = np.where(bad, 1.0, det)
        A = np.where(bad[:, None, None], np.eye(2), A)
        q = np.where(np.isfinite(gt / sc), gt / sc, 0)
        dt = np.stack(
            [A[:, 1, 1] * q[:, 0] - A[:, 0, 1] * q[:, 1],
             A[:, 0, 0] * q[:, 1] - A[:, 0, 1] * q[:, 0]], 1
        ) / det[:, None] / sc
        d = np.einsum("nij,nj->ni", J, dt)
        # Where L is linear to rounding (a small shape, far from its
        # cut-off), Newton's step is no guide: then also try steps along the
        # slope, from tiny to far, and keep the best. L is concave, so the
        # best of these is uphill whenever any step is.
        dg = np.stack([gt[:, 0] * b0**2, gt[:, 1] * (1 + np.abs(c0)) ** 2], 1)
        dg = np.einsum("nij,nj->ni", J, dg / np.maximum(np.abs(dg).max(1), 1e-300)[:, None])
        dirs = [(d, 2.0 ** -np.arange(0, 12))] if True else []
        dirs.append((dg, 2.0 ** np.arange(-30, 12)))
        top = L0.copy()
        nb, nc = b0.copy(), c0.copy()
        for D, ts in dirs:
            T = ts[None, :] * np.ones((len(on), 1))
            cap = 0.9 * b0 / np.maximum(-D[:, 0], 1e-300)  # keep beta > 0
            T = np.minimum(T, cap[:, None])
            bb = (b0[:, None] + T * D[:, 0:1]).ravel()
            cc = (c0[:, None] + T * D[:, 1:2]).ravel()
            rep = type(law)(*(np.repeat(a_[on], T.shape[1]) for a_ in law.args))
            v = value(rep, parts, bb, cc).reshape(T.shape)
            v = np.where(np.isfinite(v), v, -np.inf)
            j = np.argmax(v, 1)
            vj = v[np.arange(len(on)), j]
            up = vj > top
            top = np.where(up, vj, top)
            nb = np.where(up, bb.reshape(T.shape)[np.arange(len(on)), j], nb)
            nc = np.where(up, cc.reshape(T.shape)[np.arange(len(on)), j], nc)
        moved = top > L0 + 1e-13 * (1 + np.abs(L0))
        beta[on], c[on] = nb, nc
        on = on[moved]  # the rest are at their peak, up to rounding
        if not len(on):
            break
    return value(law, parts, beta, c), beta, c
