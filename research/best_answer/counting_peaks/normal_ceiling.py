"""Is this the best Normal (or LogNormal)? A ceiling over every mean and spread.

    python normal_ceiling.py

Any rows in any windows. docs/proofs/counting_peaks.rst, Theorems 13 to 15.
With k = 1 / sigma^2 and eta = mu / sigma^2 a row is A(range) - A(window), A(S)
the log of the integral of e^{eta y - k y^2 / 2} over S. All derivatives are
cumulants, taken by one Gauss rule. The numbers here are plain, not intervals:
SLACK times the sizes of all terms is added to each ceiling for the rounding.
"""

import sys
import time

import numpy as np
from scipy.special import erfcx, log_ndtr

INF = np.inf
SLACK = 1e-12
np.seterr(over="ignore", invalid="ignore")
DROP = 45.0  # a stretch is cut where the density has fallen by e^-45
_X, _W = np.polynomial.legendre.leggauss(120)
_X, _W = (_X + 1) / 2, _W / 2


class Stretches:
    """[p, q], ends at infinity allowed, under e^{eta y - k y^2 / 2}."""

    def __init__(self, p, q):
        self.p, self.q = p, q

    def nodes(self, k, eta):
        """anchor, y - anchor, weights, log of the integral over e^{g(anchor)}.

        k, eta: one number for each piece (first axis); rows on the second.
        The anchor is where the density is highest.
        """
        k, eta = k[:, None], eta[:, None]
        with np.errstate(all="ignore"):
            top = np.where(k > 0, eta / k, np.where(eta > 0, INF, -INF))
        A = np.clip(top, self.p, self.q)
        A = np.where(np.isfinite(A), A, 0.0)
        fall = np.abs(eta - k * A)
        fall = np.where((top > self.p) & (top < self.q), 0.0, fall)
        t, w = [], []
        for room, sign in ((self.q - A, 1.0), (A - self.p, -1.0)):
            with np.errstate(all="ignore"):
                # fall T + k T^2 / 2 = DROP
                T = 2 * DROP / (fall + np.sqrt(fall**2 + 2 * k * DROP))
            T = np.minimum(
                np.where(np.isnan(T), INF, T), np.maximum(room, 0.0)
            )
            s = T[..., None] * _X
            with np.errstate(all="ignore"):
                e = np.exp(-fall[..., None] * s - k[..., None] * s**2 / 2)
            t.append(sign * s)
            w.append(np.where(T[..., None] > 0, e * T[..., None] * _W, 0.0))
        t, w = np.concatenate(t, -1), np.concatenate(w, -1)
        size = w.sum(-1)
        with np.errstate(all="ignore"):
            return A, t, w / size[..., None], np.log(size)


def _different(p, q, n):
    """The different stretches and the number of rows of each."""
    z, at = np.unique(np.stack([p, q], 1), axis=0, return_inverse=True)
    return Stretches(z[:, 0], z[:, 1]), np.bincount(at.ravel(), weights=n)


class Rows:
    """Failed in (a, e] (a == e: at that age), seen in (l, r], n units.

    Ages of a Normal, or their logs for a LogNormal; -inf and inf allowed.
    """

    def __init__(self, a, e, l=-INF, r=INF, n=1.0):
        a, e, l, r, n = np.broadcast_arrays(a, e, l, r, n)
        a, e, l, r, n = (np.array(v, float).ravel() for v in (a, e, l, r, n))
        if not (
            np.all(l <= a)
            and np.all(a <= e)
            and np.all(e <= r)
            and np.all(l < r)
        ):
            raise ValueError("l <= a <= e <= r")
        keep = ~((a == l) & (e == r))
        a, e, l, r, n = (v[keep] for v in (a, e, l, r, n))
        t = np.concatenate([a, e, l, r])
        t = t[np.isfinite(t)]
        self.low, self.scale = t.min(), max(np.ptp(t), 1e-300)
        a, e, l, r = ((v - self.low) / self.scale for v in (a, e, l, r))
        self._set(a, e, l, r, n)

    def _set(self, a, e, l, r, n):
        self.a, self.e, self.l, self.r, self.n = a, e, l, r, n
        self.exact = a == e
        x = self.exact
        # what the rows add, by different ranges and different windows
        self.parts = [
            (sign, *_different(p, q, w))
            for sign, p, q, w in ((1.0, a[~x], e[~x], n[~x]), (-1.0, l, r, n))
            if len(p)
        ]
        # known ages: their number, sum and sum of squares, about the age
        # that most units speak of
        z, c = np.concatenate([a, e, l, r]), np.tile(n, 4)
        ages, at = np.unique(z[np.isfinite(z)], return_inverse=True)
        self.mid = ages[np.argmax(np.bincount(at, weights=c[np.isfinite(z)]))]
        y = a[x] - self.mid
        self.sums = n[x].sum(), (n[x] * y).sum(), (n[x] * y * y).sum()

    def values(self, k, eta):
        """The log-likelihood, its slope and bend in eta, and its terms' size."""
        N, s1, s2 = self.sums
        # about the middle: e^{b (y - mid) - k (y - mid)^2 / 2}
        b = eta - k * self.mid
        value = b * s1 - k * s2 / 2
        size = np.abs(b) * np.abs(s1) + k * s2 + N
        slope = s1 + 0.0 * k
        bend = 0.0 * k
        for sign, st, n in self.parts:
            A, t, w, L = st.nodes(k, eta)
            z = A - self.mid
            g = z * b[:, None] - k[:, None] * z * z / 2
            m = (w * t).sum(-1)
            var = (w * (t - m[..., None]) ** 2).sum(-1)
            value = value + sign * (n * (g + L)).sum(-1)
            size = size + (n * (np.abs(g) + np.abs(L) + 1)).sum(-1)
            slope = slope + sign * (n * (z + m)).sum(-1)
            bend = bend + sign * (n * var).sum(-1)
        return value, slope, bend, size

    def ridge(self, k):
        """The best eta at each k, by halving, then Newton."""
        k = np.asarray(k, float)
        lo, hi = -np.ones(k.shape), np.ones(k.shape)
        for _ in range(200):
            up, down = self.values(k, hi)[1] > 0, self.values(k, lo)[1] < 0
            if not (up.any() or down.any()):
                break
            hi, lo = np.where(up, 2 * hi + k, hi), np.where(
                down, 2 * lo - k, lo
            )
        for _ in range(60):
            c = (lo + hi) / 2
            up = self.values(k, c)[1] > 0
            lo, hi = np.where(up, c, lo), np.where(up, hi, c)
        return (lo + hi) / 2

    def line(self, k, eta):
        """The slope of the ridge, - l_{k eta} / l_{eta eta}."""
        z = 0.0
        for sign, st, n in self.parts:
            A, t, w, _ = st.nodes(k, eta)
            y = A[..., None] + t
            c = (w * (y - (w * y).sum(-1, keepdims=True)) * -(y**2) / 2).sum(
                -1
            )
            z = z + sign * (n * c).sum(-1)
        return -z / self.values(k, eta)[2]

    def ceiling(self, u, v, at=None):
        """An upper bound of the ridge on each piece u <= k <= v (Theorem 13)."""
        m = (u + v) / 2 if at is None else at
        eta = self.ridge(m)
        turn = self.line(m, eta)
        back, on = u - m, v - m
        h = np.maximum(-back, on)
        value, S, bend, size = self.values(m, eta)
        M0 = -bend
        # how far eta can be from the line: a guess, checked at the end
        N, s1, s2 = self.sums
        c0 = turn - self.mid
        D = c0 * s1 - s2 / 2
        D2 = S1 = 0.0
        parts = []
        for sign, st, n in self.parts:
            A, t, w, _ = st.nodes(m, eta)
            mean = (w * t).sum(-1, keepdims=True)
            y = t - mean
            Y = A[..., None] + mean
            # f = turn y - y^2 / 2 is the slope of the exponent on the line
            var = (w * y**2).sum(-1, keepdims=True)
            f = (turn[:, None, None] - Y) * y - (y**2 - var) / 2
            z = Y - self.mid
            Ef = (c0[:, None, None] * z - (z**2 + var) / 2)[..., 0]
            D = D + sign * (n * Ef).sum(-1)
            D2 = D2 + sign * (n * (w * f**2).sum(-1)).sum(-1)
            S1 = S1 + sign * (n * (w * f * y).sum(-1)).sum(-1)
            parts.append((y, f, w, n))
        first = 0.0
        for y, f, w, n in parts:
            F3 = np.cbrt((w * np.abs(f) ** 3).sum(-1))
            Y3 = np.cbrt((w * np.abs(y) ** 3).sum(-1))
            first = first + (n * F3**2 * Y3).sum(-1)
        M0 = np.maximum(M0, 1e-300)
        rho = 3 * (np.abs(S) + np.abs(S1) * h + 2 * first * h * h) / M0
        rho = rho + 1e-9 / np.sqrt(M0)
        out = np.full(m.shape, INF)
        for _ in range(3):
            third, mixed, cube, flat = 0.0, 0.0, 0.0, 0.0
            moved = np.zeros(m.shape)
            for y, f, w, n in parts:
                a4 = b4 = a2 = b2 = 0.0
                for d in (back, on):
                    for g in (-rho, rho):
                        grow = d[:, None, None] * f + g[:, None, None] * y
                        q = w * np.exp(grow)
                        # where a stretch was cut the moved law has to have
                        # fallen by e^-25 still (the bounds get 1e-6 more)
                        high = (grow * (w > 0)).max(-1).max(-1)
                        moved = np.maximum(moved, high)
                        a4 = np.maximum(a4, (q * f**4).sum(-1))
                        b4 = np.maximum(b4, (q * y**4).sum(-1))
                        a2 = np.maximum(a2, (q * f**2).sum(-1))
                        b2 = np.maximum(b2, (q * y**2).sum(-1))
                # E|f|^3 <= sqrt(E f^2 E f^4): the rule is exact to rounding
                # for these, and not for |f|^3, which has a kink
                # less their means under the moved law, which are integrals
                # of variances along the way to it
                H, P, c = h[:, None], rho[:, None], np.sqrt(a2 * b2)
                more = 1 + 1e-6
                F3 = ((a2 * a4) ** (1 / 6) + H * a2 + P * c) * more
                Y3 = ((b2 * b4) ** (1 / 6) + H * c + P * b2) * more
                third = third + (n * F3**3).sum(-1)
                mixed = mixed + (n * F3**2 * Y3).sum(-1)
                flat = flat + (n * F3 * Y3**2).sum(-1)
                cube = cube + (n * Y3**3).sum(-1)
            M = M0 - h * flat - rho * cube
            s = np.abs(S) + np.abs(S1) * h + mixed * h * h / 2
            ok = (M > 0) & (rho * M >= 2 * s) & (moved <= 20)
            rise = s * s / (2 * np.where(ok, M, 1.0))
            level = np.abs(D) * h + np.maximum(D2, 0) * h * h / 2
            with np.errstate(all="ignore"):
                level = np.where(
                    D2 < 0, np.fmin(level, D * D / (2 * -D2)), level
                )
            U = value + level + third * h**3 / 6 + rise
            U = U + SLACK * (size + (np.abs(D) + self.n.sum()) * h)
            out = np.where(ok, np.fmin(out, U), out)
            rho = np.where(
                ok | ~(M > 0), rho, 2.5 * s / np.where(M > 0, M, 1.0)
            )
            if np.all(np.isfinite(out)):
                break
        return np.where(np.isnan(out), INF, out)

    def fewer(self):
        """The same without the rows open to one side, which add at most 0.

        At a large spread they can be next to 0, while their bends are huge.
        """
        out = []
        for drop in (np.isneginf(self.a), np.isposinf(self.e)):
            k = ~drop
            if not drop.any() or not k.any():
                continue
            z = [v[k] for v in (self.a, self.e, self.l, self.r, self.n)]
            if np.any(z[0] > z[2]) and np.any(z[1] < z[3]):
                rows = Rows.__new__(Rows)
                rows._set(*z)
                out.append(rows)
        return out

    # the ends
    def narrow(self, K):
        """An upper bound for every k >= K (Theorem 14)."""
        a, e, l, r, n, x = self.a, self.e, self.l, self.r, self.n, self.exact
        early, late = e < r, a > l
        if not (early.any() and late.any()):
            return INF
        q, p = e[early].min(), a[late].max()
        if not x.any():
            if q > p:
                return INF
            tau = (q + p) / 2
            one = early & (e <= tau)
            two = ~one & late & (a >= tau)
            k = one | two
            rows = Rows.__new__(Rows)
            rows._set(
                np.where(one, -INF, a)[k],
                np.where(one, e, INF)[k],
                np.where(one, -INF, l)[k],
                np.where(one, r, INF)[k],
                n[k],
            )
            c = np.array([float(K)])
            return float(rows.ceiling(c, c)[0])
        if not q < p or np.any(x & ((a == l) | (a == r))):
            return INF
        G = (p - q) / 2
        w = np.minimum(a - l, r - a)
        with np.errstate(divide="ignore"):  # w = 0: a row not used below
            each = np.where(
                x, 0.5 + np.log(np.maximum(np.sqrt(K), 1 / w)), 0.0
            )
        best = -INF
        for side, room in (
            (early & (e == q), r - e),
            (late & (a == p), a - l),
        ):
            s = np.minimum(room, G / 2)
            z = K * G / 2 * s
            with np.errstate(divide="ignore"):  # z = 0: not of this side
                gain = np.log(K * G / 2) - np.log(np.expm1(np.minimum(z, 700)))
            gain = np.where(x, gain, -z)
            t = np.where(side, gain, each)
            up = 0.5 * n[x & ~side].sum() + n[x & side].sum()
            if not up < (n * np.where(side, z, 0.0)).sum():
                return INF
            best = max(best, float((n * t).sum()))
        return best + 1e-9 * (1 + abs(best) + (n * np.abs(each)).sum())

    def wide(self, k):
        """An upper bound for every 0 < k' <= k (Theorem 15)."""
        return min(self._from_zero(k), self._flat(k))

    def _from_zero(self, k):
        """The piece [0, k], from the exponential laws at its end."""
        up, down = np.isneginf(self.l), np.isposinf(self.r)
        best = INF
        for left, right, sign in ((up, down, -1.0), (down, up, 1.0)):
            # sign -1: laws that fall. left: windows open on the wrong side
            tail = np.isneginf(self.a) if sign < 0 else np.isposinf(self.e)
            if np.any(left & ~tail):
                continue
            keep = ~left
            if not keep.any():
                continue
            rows = Rows.__new__(Rows)
            rows._set(
                *(z[keep] for z in (self.a, self.e, self.l, self.r, self.n))
            )
            if right[keep].any():
                # at k = 0 a best eta below 0 (above, for the other side)
                probe = rows.values(np.zeros(1), np.array([sign * 1e-6]))[1][0]
                if not probe * sign > 0:
                    continue
            with np.errstate(all="ignore"):
                got = rows._ceiling_from_zero(
                    np.array([float(k)]), sign, right[keep].any()
                )
            best = min(best, got)
        return best

    def _ceiling_from_zero(self, k, sign, one_side):
        old = self.ridge
        if one_side:

            def ridge(z):
                lo, hi = np.full(z.shape, 1e-6), np.full(z.shape, 1.0)
                for _ in range(60):
                    s = self.values(z, sign * hi)[1] * sign > 0
                    if not s.any():
                        break
                    hi = np.where(s, 2 * hi, hi)
                for _ in range(60):
                    c = (lo + hi) / 2
                    s = self.values(z, sign * c)[1] * sign > 0
                    lo, hi = np.where(s, c, lo), np.where(s, hi, c)
                return sign * (lo + hi) / 2

            self.ridge = ridge
        try:
            got = self.ceiling(np.zeros(1), k, at=np.zeros(1))
        finally:
            self.ridge = old
        return float(got[0])

    def _flat(self, k):
        """All laws of a small k, by c = mu / sigma: a concave bound in c."""
        a, e, l, r, n, x = self.a, self.e, self.l, self.r, self.n, self.exact
        s = np.sqrt(k)
        lo, hi = np.isneginf(l), np.isposinf(r)
        both, shut = lo & hi, ~lo & ~hi
        width = np.where(shut, r - l, 1.0)
        length = np.where(x, 1.0, np.where(np.isfinite(e - a), e - a, 1.0))
        log_h = _log_hazard

        def bound(c, Z):
            """Rows by columns of c; Z: |c| <= Z there, or None for beyond."""
            c = c[:, None]
            t = np.zeros((len(c), len(n)))
            failed, runs = both & np.isneginf(a), both & np.isposinf(e)
            t = np.where(failed, log_ndtr(s * e - c), t)
            t = np.where(runs, log_ndtr(c), t)
            middle = both & ~failed & ~runs
            away = np.maximum(np.maximum(-c, c - s), 0.0)
            peak = np.log(s * length) - 0.5 * np.log(2 * np.pi)
            t = np.where(middle, peak - away**2 / 2, t)
            after = ~lo & hi & np.isfinite(e)
            size = np.where(x, 1.0, e - l)
            t = np.where(after, np.log(s * size) + log_h(s - c), t)
            before = lo & ~hi & np.isfinite(a)
            size = np.where(x, 1.0, r - a)
            t = np.where(before, np.log(s * size) + log_h(c), t)
            if Z is None:
                far = np.log(1 / width + s * np.abs(c) + k)
                t = np.where(shut & x, far, t)
            else:
                t = np.where(
                    shut, np.log(length / width) + (s * Z + k) * width, t
                )
            return (n * t).sum(-1)

        Z = max(k**-0.25, 2.0)
        found = -INF
        for u, v, z in ((-Z, Z, Z), (Z, 1e4 * Z, None), (-1e4 * Z, -Z, None)):
            found = max(found, _top(lambda c: bound(c, z), u, v))
        # beyond 1e4 Z: the slope there goes on outwards
        for c in (1e4 * Z, -1e4 * Z):
            y = bound(np.array([c, c * (1 + 1e-6)]), None)
            if not y[1] <= y[0]:
                return INF
        return float(found + 1e-9 * (1 + abs(found) + n.sum()))

    def best_found(self, grid=300):
        t = np.unique(np.r_[self.a, self.e, self.l, self.r])
        gap = np.diff(t[np.isfinite(t)]).min(initial=1.0)
        k = np.geomspace(1e-3, 1e3 / gap**2, grid)
        value = lambda c: self.values(c, self.ridge(c))[0]
        y = value(k)
        y = np.where(np.isfinite(y), y, -INF)
        top = []
        for i in range(1, grid - 1):
            near = max(y[i - 1], y[i + 1]) + 1e-9 * (1 + abs(y[i]))
            if y[i] > near:
                lo, hi = k[i - 1], k[i + 1]
                for _ in range(14):
                    c = np.geomspace(lo, hi, 9)
                    j = int(np.argmax(value(c)))
                    lo, hi = c[max(j - 1, 0)], c[min(j + 1, 8)]
                top.append((float(value(np.array([c[j]]))[0]), float(c[j])))
        if not top:
            return None
        v, c = max(top)
        mu = self.ridge(np.array([c]))[0] / c
        return dict(
            value=v,
            k=c,
            mu=self.low + self.scale * mu,
            sigma=self.scale / np.sqrt(c),
            humps=len(top),
        )

    def prove(self, value, within=1e-6, limit=20000):
        aim = value + within
        low, high = 1.0, 1.0
        for _ in range(80):
            if self.wide(low) < aim:
                break
            low /= 3
        else:
            return (
                False,
                0,
                "the ceiling at large spreads is not below the fit",
            )
        for _ in range(80):
            if self.narrow(high) < aim:
                break
            high *= 2
        else:
            return (
                False,
                0,
                "the ceiling at small spreads is not below the fit",
            )
        ed = np.geomspace(low, max(high, 2 * low), 33)
        u, v = ed[:-1], ed[1:]
        pieces = 0
        for _ in range(60):
            pieces += len(u)
            if pieces > limit:
                break
            bad = ~(self.ceiling(u, v) < aim)
            for rows in self.fewer():
                if bad.any():
                    bad[bad] = ~(rows.ceiling(u[bad], v[bad]) < aim)
            u, v = u[bad], v[bad]
            if not len(u):
                return (
                    True,
                    pieces,
                    f"k from {low:.3g} to {high:.3g} by pieces",
                )
            c = (u + v) / 2
            u, v = np.concatenate([u, c]), np.concatenate([c, v])
        return False, pieces, f"pieces left near k = {u[0]:g}"


def _log_hazard(z):
    """log(phi(z) / (1 - Phi(z)))."""
    far = 0.5 * np.log(2 / np.pi) - np.log(erfcx(np.maximum(z, -5) / 2**0.5))
    low = -(z**2) / 2 - 0.5 * np.log(2 * np.pi) - log_ndtr(-z)
    return np.where(z > -5, far, low)


def _top(f, u, v):
    """An upper bound of a concave f on [u, v] from values: by chords."""
    c = np.linspace(u, v, 401)
    for _ in range(12):
        y = f(c)
        j = int(np.argmax(y))
        lo, hi = max(j - 2, 0), min(j + 2, 400)
        if (
            lo == 0
            and u == c[0]
            and j <= 2
            or hi == 400
            and v == c[-1]
            and j >= 398
        ):
            lo, hi = (0, max(hi, 3)) if j <= 2 else (min(lo, 397), 400)
        c, last = np.linspace(c[lo], c[hi], 401), (c, y, j)
    c, y, j = last
    # a concave function is below its chords, carried on
    best = y[j]
    if 1 < j < len(c) - 2:
        left = y[j] + max(y[j - 1] - y[j - 2], 0.0)
        right = y[j] + max(y[j + 1] - y[j + 2], 0.0)
        return max(left, right)
    d = np.abs(np.diff(y)).max()
    return best + d


def many_peaks(K, R, N, m=20, p0=0.9):
    """The data of Theorem 8 with c = 1, d = 9, in units of the first window."""
    s = float(R) ** -np.arange(1, K + 1)
    z = np.zeros(K)
    return Rows(
        np.r_[-INF, 0, -s, z],
        np.r_[0, INF, z, 9 * s],
        np.r_[-INF, -INF, -s, -s],
        np.r_[INF, INF, 9 * s, 9 * s],
        np.r_[N * p0, N * (1 - p0), np.full(2 * K, m / 2)],
    )


if __name__ == "__main__":
    i = INF
    samples = {
        "60 failures, seen from 0 to 3": None,
        "found failed, running, intervals, windows": Rows(
            [-i, 0.0, 2.0, 3.0, 1.0, 4.0],
            [2.5, 3.0, 4.0, i, 2.0, 5.0],
            [-i, 0.0, -i, -i, 0.5, 1.0],
            [i, 6.0, i, i, i, 7.0],
            [4, 6, 5, 7, 2, 3],
        ),
    }
    y = np.random.default_rng(1).normal(2.0, 1.0, 200)
    y = y[(y > 0) & (y < 3)][:60]
    samples["60 failures, seen from 0 to 3"] = Rows(y, y, 0.0, 3.0)
    samples["Theorem 8, K = 3"] = many_peaks(3, 40, 2000)
    for name, rows in samples.items():
        t0 = time.perf_counter()
        fit = rows.best_found()
        t1 = time.perf_counter()
        ok, pieces, why = rows.prove(fit["value"])
        t2 = time.perf_counter()
        print(
            f"{name}: mean {fit['mu']:.6g}, spread {fit['sigma']:.6g}, "
            f"{fit['humps']} hump(s), {t1 - t0:.2f} s; "
            + ("PROVEN the best within 1e-6" if ok else "NOT PROVEN")
            + f" ({why}; {pieces} pieces, {t2 - t1:.2f} s)"
        )
    sys.exit(0)
