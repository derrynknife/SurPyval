"""Is this the best Weibull? A ceiling over every shape and rate, or no answer.

    python ceiling.py

Any rows in any windows: a failure at a known age, in a range, found failed or
still running, each seen only in (l, r]. docs/proofs/counting_peaks.rst,
Theorems 10 and 11. No peak is counted: pieces of the shape whose ceiling is
above the best value found are cut in two until none is left. All numbers in a
ceiling are intervals, rounded outwards.
"""

import sys
import time

import numpy as np
from ball import I, phi1, rising
from count_peaks import psi

INF = np.inf


def sum_rows(x):
    """Sum over the last axis, with its rounding."""
    size = np.maximum(np.abs(x.lo), np.abs(x.hi)).sum(-1)
    pad = 1.2e-16 * x.lo.shape[-1] * size
    return I(x.lo.sum(-1) - pad, x.hi.sum(-1) + pad)


def col(x):
    return I(x.lo[:, None], x.hi[:, None])


def pick(k, a, b):
    return I(np.where(k, a.lo, b.lo), np.where(k, a.hi, b.hi))


def log1mexp(z):
    """log(1 - e^-z), rising, for z >= 0; -inf at 0."""

    def at(p):
        with np.errstate(all="ignore"):
            q = I(-np.minimum(p, 700.0)).expm1()
            v = I(np.maximum(-q.hi, 0.0), np.maximum(-q.lo, 0.0)).log()
        lo = np.where(p > 0, v.lo, -INF)
        return I(
            np.where(p > 700, -1e-300, lo),
            np.where(p > 0, np.minimum(v.hi, 0), -INF),
        )

    return rising(at, z)


def per_size(z):
    """log((1 - e^-z) / z), falling from 0, for z >= 0."""

    def at(p):
        x = np.minimum(p, 1e200)
        big = x > 30
        y = np.where(big, x, 1.0)
        far = -I(y).log()
        near = phi1(-np.where(big, 1.0, x)).log()
        return pick(big, I(far.lo - 1e-12, far.hi), near)

    a, b = at(z.hi), at(z.lo)
    return I(np.where(z.hi > 1e200, -INF, a.lo), b.hi)


def eta(z):
    """z / (e^z - 1), falling from 1 to 0."""
    r = 1.0 - psi(I(np.minimum(z.lo, 1e8), np.minimum(z.hi, 1e8)))
    # beyond 700 the difference would be rounding only
    hi = np.where(z.lo > 40, np.exp(-np.minimum(z.lo, 700.0) / 2), r.hi)
    return I(np.where(z.hi > 40, 0.0, r.lo), hi).meet(I(0.0, 1.0))


def small_psi(z):
    """1 - eta(z), rising from 0 to 1, with its relative size at small z."""
    top = 1.0 - eta(z)
    r = psi(I(np.minimum(z.lo, 1e6), np.minimum(z.hi, 1e6)))
    return pick(z.hi > 1e6, top, r).meet(I(0.0, 1.0))


class Stretch:
    """(p, q] on the log age, p = -inf allowed: log of theta int e^{b y} dy."""

    def __init__(self, p, q):
        self.start = np.isneginf(p)
        self.none = ~(q > p)
        self.end = np.isposinf(q)
        self.q = np.where(self.end | self.none, 0.0, q)
        self.p = np.where(self.start | self.none, self.q - 1, p)
        self.p = np.where(self.end, 0.0, self.p)
        w = I(np.where(self.end, 1.0, self.q)) - self.p
        self.w = I(
            np.where(self.none | self.start | self.end, 1.0, w.lo),
            np.where(self.none | self.start | self.end, 1.0, w.hi),
        )

    def log_size(self, b, phi, rate):
        """log z, z the cumulative hazard over the stretch.

        rate: phi is the log of lambda; else of theta = lambda b.
        """
        u = b * self.w
        s = b * self.q
        with np.errstate(all="ignore"):
            lb = I(np.where(b.lo > 0, b.lo, 1.0)).log()
            lb = I(
                np.where(b.lo > 0, lb.lo, -INF),
                I(np.maximum(b.hi, 1e-300)).log().hi,
            )
        # without phi and log b, for the ratio of two such sizes:
        # e^{b q} (1 - e^{-u}) / b
        self.shape_only = s + self.w.log() + per_size(u)
        # and b times that, also from the start
        self.times = pick(self.start, s, s + log1mexp(u))
        v = s + log1mexp(u) if rate else self.shape_only
        if not rate:
            s = s - lb
        out = pick(self.start, s, v) + phi
        out = pick(self.none, I(-INF), out)
        return pick(self.end, I(INF), out)

    def pull(self, b, slope, rate):
        """The slope of log z in b, where phi has the given slope; b > 0."""
        u = b * self.w
        q = I(self.q) * I(np.ones_like(b.lo))
        if rate:
            out = pick(self.start, q, q + eta(u) / b)
        else:
            out = q - pick(self.start, I(1.0), psi(u)) / b
        out = out + slope
        return pick(self.none | self.end, I(0.0), out)


def size(log_z):
    with np.errstate(all="ignore"):
        lo = np.where(
            log_z.lo > 600, 1e260, I(np.minimum(log_z.lo, 600)).exp().lo
        )
        hi = np.where(
            log_z.hi > 600, INF, I(np.minimum(log_z.hi, 600)).exp().hi
        )
    return I(np.maximum(lo, 0), hi)


class Rows:
    """Failed in (a, e] (a == e: at that age), seen in (l, r], n units."""

    def __init__(self, a, e, l=0.0, r=INF, n=1.0):
        a, e, l, r, n = np.broadcast_arrays(a, e, l, r, n)
        a, e, l, r, n = (np.array(v, float).ravel() for v in (a, e, l, r, n))
        if not (
            np.all(l <= a)
            and np.all(a <= e)
            and np.all(e <= r)
            and np.all(l < r)
        ):
            raise ValueError("l <= a <= e <= r")
        keep = ~((a == l) & (e == r))  # such a row says nothing
        a, e, l, r, n = (v[keep] for v in (a, e, l, r, n))
        # the unit of age: the age that most units speak of
        t, c = np.concatenate([a, e, l, r]), np.tile(n, 4)
        t, c = t[(t > 0) & np.isfinite(t)], c[(t > 0) & np.isfinite(t)]
        ages, at = np.unique(t, return_inverse=True)
        self.unit = float(ages[np.argmax(np.bincount(at, weights=c))])
        with np.errstate(divide="ignore"):
            # the logs, as the computer has them, are the data
            a, e, l, r = (np.log(v / self.unit) for v in (a, e, l, r))
        self.a, self.e, self.l, self.r, self.n = a, e, l, r, n
        self._ready()

    def _ready(self):
        a, e, l, r = self.a, self.e, self.l, self.r
        self.exact = a == e
        self.before = Stretch(l, a)
        self.inside = Stretch(
            np.where(self.exact, -1.0, a), np.where(self.exact, 0.0, e)
        )
        self.window = Stretch(l, r)
        self.reach = np.abs(
            np.r_[a, e, l, r][np.isfinite(np.r_[a, e, l, r])]
        ).max()
        # does some unit watched from the start say that it did not fail at once?
        self.rate = bool(np.any(np.isneginf(l) & (a > -INF)))

    # plain numbers, to find where to look
    def plain(self, b, phi, slope=False):
        """The log-likelihood, or its slope in phi, at arrays b, phi."""
        b, phi = b[:, None], phi[:, None]
        with np.errstate(all="ignore"):

            def z(st):
                u = b * st.w.lo
                v = b * st.p + np.log(st.w.lo) + u + np.log(-np.expm1(-u) / u)
                s = b * st.q
                if self.rate:
                    v = v + np.log(b)
                else:
                    s = s - np.log(b)
                v = np.where(st.start, s, v) + phi
                v = np.where(st.none, -INF, np.where(st.end, INF, v))
                return np.exp(np.minimum(v, 700.0))

            h, i, w = z(self.before), z(self.inside), z(self.window)
            if slope:
                # 1 - x / (e^x - 1), right also where x is next to 0
                def f(x):
                    y = np.clip(x, 1e-4, 600.0)
                    return np.where(x < 1e-4, x / 2, 1 - y / np.expm1(y))

                t = -h + f(w) - np.where(self.exact, 0.0, f(i))
            else:
                f = lambda x: np.log(-np.expm1(-x))
                k = (
                    phi
                    + b * np.where(self.exact, self.a, 0)
                    + (np.log(b) if self.rate else 0)
                )
                t = -h + np.where(self.exact, k, f(i)) - f(w)
            t = (self.n * t).sum(-1)
            return (
                t if slope else np.where(np.isnan(t) | np.isposinf(t), -INF, t)
            )

    def ridge(self, b):
        """The best phi at each b by halving; low where the best is at 0."""
        top = 60 + b * (self.reach + 1)
        lo, hi = -top - 40, top + 40
        for _ in range(70):
            c = (lo + hi) / 2
            up = self.plain(b, c, True) >= 0
            lo, hi = np.where(up, c, lo), np.where(up, hi, c)
        return lo

    def small(self, b):
        """A phi at which the hazard up to every finite age is 1e-4 at most."""
        t = np.r_[self.a, self.e, self.r]
        top = -9.2 - b * t[np.isfinite(t)].max()
        return top if self.rate else top + np.log(np.minimum(b, 1.0))

    # the ceiling
    def terms(self, b, phi, slope, want):
        """value, slope in phi, slope along the curve, over boxes; I each."""
        b, phi = col(b), col(phi)
        z = [
            size(s.log_size(b, phi, self.rate))
            for s in (self.before, self.inside, self.window)
        ]
        h, i, w = z
        k = self.exact
        out = {}
        if "value" in want:
            x = phi + b * np.where(k, self.a, 0.0)
            if self.rate:
                with np.errstate(all="ignore"):
                    x = x + I(
                        np.where(
                            b.lo > 0,
                            I(np.maximum(b.lo, 1e-300)).log().lo,
                            -INF,
                        ),
                        I(b.hi).log().hi,
                    )
            mid = pick(k, x, log1mexp(i))
            t = mid.hi - h.lo - log1mexp(w).lo
            t = t + 4e-16 * (
                np.abs(mid.hi) + np.abs(h.lo) + np.abs(log1mexp(w).lo)
            )
            # the same with the ratio of the two chances' sizes, which stays
            # where both go to 0
            f, g = self.inside, self.window
            spread = per_size(w)
            with np.errstate(all="ignore"):
                lb = I(np.maximum(b.hi, 1e-300)).log().hi
            finite = ~(f.start | g.start)
            top = np.where(
                finite,
                (f.shape_only - g.shape_only).hi,
                (f.times - g.times).hi,
            )
            other = (I(top) + per_size(i) - spread - h).hi
            t = np.where(~(f.end | g.end | k), np.fmin(t, other), t)
            at = b * np.where(k, self.a, 0.0)
            top = np.where(
                g.start, (at - g.times + lb).hi, (at - g.shape_only).hi
            )
            other = (I(top) - spread - h).hi
            t = np.where(k & ~g.end, np.fmin(t, other), t)
            t = self.n * np.where(np.isnan(t), INF, t)
            t = np.where(self.idle, np.minimum(t, 0.0), t)
            out["value"] = sum_rows(I(t)).hi
        if "slope" in want:
            # eta(i) - eta(w) - h, right also where all three are next to 0
            t = small_psi(w) - pick(k, I(0.0), small_psi(i))
            t = pick(self.inside.end & self.window.end, I(0.0), t) - h
            out["slope"] = sum_rows(self.n * t)
        if "along" in want:
            g = col(slope)
            ph, pi, pw = (
                s.pull(b, g, self.rate)
                for s in (self.before, self.inside, self.window)
            )
            x = g + np.where(k, self.a, 0.0)
            if self.rate:
                x = x + 1.0 / b
            t = pick(k, x, eta(i) * pi) - eta(w) * pw - h * ph
            out["along"] = sum_rows(self.n * t)
        return out

    idle = False

    def ceiling(self, u, v, aim=INF):
        """An upper bound of l* on each piece [u, v], u > 0 (Theorem 10).

        inf without more work where the line alone is not below aim.
        """
        mid = np.sqrt(u * v)
        phi = self.ridge(mid)
        # where the best rate is 0, or next to it, a small one does
        least = self.small(mid)
        d = (v - u) / 8
        turn = (self.ridge(mid + d) - self.ridge(mid - d)) / (2 * d)
        low = self.plain(mid, phi, True)
        turn = np.where((np.abs(low) < 1e-3) & (phi > least), turn, 0.0)
        phi, turn = np.maximum(phi, least), np.nan_to_num(turn)
        b = I(u, v)
        step = b - mid
        line = phi + I(turn) * step
        at = self.terms(I(mid), I(phi), I(turn), ("value",))["value"]
        q = self.terms(b, line, I(turn), ("slope", "along"))
        along = (q["along"] * step).hi
        value = at + along + 1e-15 * (np.abs(at) + np.abs(along))
        near = np.nonzero(value < aim)[0]
        out = np.full(value.shape, INF)
        if len(near):
            out[near] = value[near] + self._aside(
                b[near], line[near], q["slope"][near]
            )
        return out

    def _aside(self, b, line, s):
        """What a better rate can add to the value on the line."""
        best = np.full(s.lo.shape, INF)
        # a guess of how far the best rate can be, then others; each is checked
        m, x = (b.lo + b.hi) / 2, (line.lo + line.hi) / 2
        bend = self.plain(m, x - 1e-3, True) - self.plain(m, x + 1e-3, True)
        size = np.maximum(np.abs(s.lo), np.abs(s.hi))
        with np.errstate(all="ignore"):
            guess = np.clip(1.3 * size / (bend / 2e-3) + 1e-9, 1e-9, 1.0)
        guess = np.where(np.isfinite(guess), guess, 1.0)
        for far in (guess, 3 * guess, 0.03, 0.3, 3.0, 10.0):
            k = np.nonzero(np.isinf(best))[0]
            if not len(k):
                break
            f = np.broadcast_to(far, best.shape)[k]
            up = (
                self.terms(b[k], line[k] + f, None, ("slope",))["slope"].hi < 0
            )
            down = (
                self.terms(b[k], line[k] - f, None, ("slope",))["slope"].lo > 0
            )
            more = np.maximum(s.hi[k], 0) * np.expm1(f) * (1 + 1e-12)
            # without a check on this side the rate can go down to 0
            less = np.maximum(-s.lo[k], 0) * np.where(down, -np.expm1(-f), 1.0)
            fine = up & (down | (f >= 0.3))
            best[k] = np.where(fine, np.maximum(more, less) * (1 + 1e-12), INF)
        return best

    def bottom(self, v):
        """An upper bound of l* on (0, v]."""
        v = np.array([v])
        phi = self.ridge(v)
        b = I(np.zeros(1), v)
        line = I(phi)
        # units watched from the start whose only news is a failure say at
        # most 0 (they go to 0 in the scale of theta)
        self.idle = np.isneginf(self.l) & np.isneginf(self.a)
        try:
            q = self.terms(b, line, None, ("value", "slope"))
            return float((q["value"] + self._aside(b, line, q["slope"]))[0])
        finally:
            self.idle = False

    def beyond(self, B):
        """An upper bound of l* on [B, oo), or inf (Theorem 11)."""
        a, e, l, r, n = self.a, self.e, self.l, self.r, self.n
        early, late = e < r, a > l
        if not (early.any() and late.any()):
            return INF
        q, p = e[early].min(), a[late].max()
        if q <= p and not self.exact.any():
            return self._beyond_ranges(B, (q + p) / 2)
        if not q < p:
            return INF
        E, P = early & (e == q), late & (a == p)
        G = (p - q) / 2
        k = self.exact
        N = n[k].sum()
        with np.errstate(over="ignore"):
            kap = lambda x: -np.expm1(-B * x)  # 1 - (l / x)^B, on logs
            spread = -(n[k] * np.log(kap(a[k] - l[k]))).sum()
            each = N * np.log(B) + spread
            g = min(G / 2, (r[E] - q).min())
            first = (
                each
                + (
                    n[E] * (np.log(1.6) - B * g - np.log(kap(r[E] - l[E])))
                ).sum()
            )
            ok = B * g * n[E].sum() > N
            z = kap((p - l[P]).min()) * np.exp(min(1.5 * B * G, 700.0))
            ok &= z >= 2 and 1.5 * G * B * (z - 1) * n[P].sum() > N
            second = each - n[P].sum() * (z - np.log(z) - 0.46)
        if not ok:
            return INF
        # plain numbers: a margin far beyond their rounding
        t = max(first, second)
        return t + 1e-9 * (1 + abs(t) + abs(each))

    def _beyond_ranges(self, B, tau):
        """The same without exact failures: worse rows, at the shape B alone."""
        one = (self.e <= tau) & (self.e < self.r)
        two = ~one & (self.a >= tau) & (self.a > self.l)
        k = one | two
        low = np.full(k.shape, -INF)
        rows = Rows.__new__(Rows)
        rows.n = self.n[k]
        rows.a = np.where(one, low, self.a)[k]
        rows.e = np.where(one, self.e, INF)[k]
        rows.l = np.where(one, low, self.l)[k]
        rows.r = np.where(one, self.r, INF)[k]
        rows._ready()
        b = np.array([float(B)])
        phi = rows.ridge(b)
        value = rows.terms(I(b), I(phi), None, ("value", "slope"))
        return float(
            (value["value"] + rows._aside(I(b), I(phi), value["slope"]))[0]
        )

    def best_found(self):
        """The highest point found by plain search: b, phi, value, humps."""
        t = np.unique(np.r_[self.a, self.e, self.l, self.r])
        t = t[np.isfinite(t)]
        # from shapes at which all ages look alike to those at which none do
        ends = 0.01 / (t[-1] - t[0]), 100 / np.diff(t).min()
        grid = int(20 * np.log(ends[1] / ends[0]))
        b = np.geomspace(*ends, grid)
        y = self.plain(b, self.ridge(b))
        top = []
        for i in range(grid):
            near = np.r_[y[max(i - 1, 0) : i], y[i + 1 : i + 2]]
            if np.isfinite(y[i]) and y[i] > near.max() + 1e-9 * abs(y[i]):
                lo, hi = b[max(i - 1, 0)], b[min(i + 1, grid - 1)]
                for _ in range(25):
                    c = np.geomspace(lo, hi, 9)
                    w = self.plain(c, self.ridge(c))
                    j = int(np.nanargmax(w))
                    lo, hi = c[max(j - 1, 0)], c[min(j + 1, 8)]
                top.append((float(w[j]), float(c[j])))
        if not top:
            return float(b[0]), 0.0, -INF, 0
        value, shape = max(top)
        return shape, float(self.ridge(np.array([shape]))[0]), value, len(top)

    def prove(self, within=1e-6, limit=20000, value=None):
        """(proven, pieces, rounds, why)."""
        if value is None:
            value = self.best_found()[2]
        aim = value + within
        low, high = 0.05, 4.0
        for _ in range(60):
            if self.bottom(low) < aim:
                break
            low /= 2
        else:
            return (
                False,
                0,
                0,
                "the ceiling next to the shape 0 is not below the fit",
            )
        for _ in range(60):
            if self.beyond(high) < aim:
                break
            high *= 1.5
        else:
            return (
                False,
                0,
                0,
                "the ceiling at large shapes is not below the fit",
            )
        ed = np.geomspace(low, high, 65)
        u, v = ed[:-1], ed[1:]
        pieces = rounds = 0
        while len(u):
            pieces += len(u)
            rounds += 1
            if pieces > limit or rounds > 60:
                return (
                    False,
                    pieces,
                    rounds,
                    f"pieces left near the shape {u[0]:g}",
                )
            bad = ~(self.ceiling(u, v, aim) < aim)
            u, v = u[bad], v[bad]
            c = np.sqrt(u * v)
            u, v = np.concatenate([u, c]), np.concatenate([c, v])
        return True, pieces, rounds, f"shapes {low:g} to {high:g} by pieces"


def three_peaks():
    return Rows(
        [0, 0, 0, 0, 5, 5, 5, 10],
        [5, 10, 10, 150, 250, 250, INF, INF],
        [0, 0, 0, 0, 0, 2, 2, 2],
        [600, 30, 600, 600, 600, INF, INF, INF],
        [2, 20, 4, 60, 12, 7, 65, 30],
    )


def many_peaks(K, R, N, m=20, p0=0.9):
    """The data of Theorem 8 with c = 1, d = 9 and the age 100 for 1."""
    s = float(R) ** -np.arange(1, K + 1)
    l, r = 100 * np.exp(-s), 100 * np.exp(9 * s)
    h = np.full(K, 100.0)
    return Rows(
        np.r_[0, 100, l, h],
        np.r_[100, INF, h, r],
        np.r_[0, 0, l, l],
        np.r_[INF, INF, r, r],
        np.r_[N * p0, N * (1 - p0), np.full(2 * K, m / 2)],
    )


if __name__ == "__main__":
    for name, rows in (
        ("three peaks, 200 units", three_peaks()),
        ("K = 3", many_peaks(3, 40, 2000)),
        ("K = 5", many_peaks(5, 40, 5000)),
        ("K = 7", many_peaks(7, 20, 9000)),
    ):
        t0 = time.perf_counter()
        b, phi, value, humps = rows.best_found()
        t1 = time.perf_counter()
        ok, pieces, rounds, why = rows.prove(value=value)
        t2 = time.perf_counter()
        print(
            f"{name}: highest found {value:.6f} at the shape {b:.6g} ({humps} humps,"
            f" {t1 - t0:.2f} s); "
            + ("PROVEN the best within 1e-6" if ok else "NOT PROVEN")
            + f" ({why}; {pieces} pieces in {rounds} rounds, {t2 - t1:.2f} s)"
        )
    sys.exit(0)
