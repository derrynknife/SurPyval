"""How many peaks has this likelihood? A count that is proven, or no answer.

    python count_peaks.py

A Gompertz (hazard theta e^{b t}) or a Weibull (theta b t^{b-1}); failures at
known ages, each in a window of its own from late entry, right truncation or
both, and units still running, with or without late entry.
docs/proofs/counting_peaks.rst, Theorems 4 and 5: the peaks are the zeros of
g(b), the slope of the ridge, at which it falls and theta(b) > 0. All numbers
are intervals, rounded outwards.
"""

import sys

import numpy as np
from ball import I, as_i, phi1, phi2, rising


class NotSettled(Exception):
    pass


def m(u):
    """1 / (1 - e^-u) - 1 / u, rising from 0 to 1, 1/2 at 0."""

    def at(p):
        # phi2(-p) / phi1(-p), which has no cancellation at either sign
        a = np.clip(-p, None, 600.0)
        q = phi2(a) / phi1(a)
        # beyond, 1 / a - 1 / (e^a - 1) is within 1e-200 below 1 / a
        far = 1.0 / I(np.maximum(-p, 1.0))
        return I(
            np.where(p < -600, far.lo - 1e-200, q.lo),
            np.where(p < -600, far.hi, q.hi),
        )

    return rising(at, as_i(u))


def _m1_at(u):
    """m'(u) = 1 / u^2 - 1 / (4 sinh^2(u / 2)) at points u >= 0; it falls."""
    small = u < 0.5
    # x = u / 2: 1 / x^2 - 1 / sinh^2 x = 1/3 - x^2/15 + 2 x^4/189 - x^6/675
    # + ...: signs in turn, sizes falling
    y = (I(np.where(small, u, 0.0)) / 2.0).sq()
    s = 1.0 / I(3.0) - y / 15.0 + 2.0 * y.sq() / 189.0
    s = (s - I(np.zeros_like(u), (y * y.sq() / 675.0).hi)) / 4.0
    w = np.where(small, 1.0, u)
    e = (-I(w)).exp()
    d = 1.0 / I(w).sq() - e / (1.0 - e).sq()
    return I(np.where(small, s.lo, d.lo), np.where(small, s.hi, d.hi))


def m1(u):
    u = as_i(u)
    lo = np.where(
        (u.lo <= 0) & (u.hi >= 0), 0.0, np.minimum(abs(u.lo), abs(u.hi))
    )
    hi = np.maximum(abs(u.lo), abs(u.hi))
    return I(_m1_at(hi).lo, _m1_at(lo).hi)


def psi(w):
    """w m(-w) = 1 - w / (e^w - 1), rising, 1 at infinity."""
    return rising(lambda p: p * m(-p), as_i(w)).meet(I(-np.inf, 1.0))


def chi(w):
    """w^2 m'(w) = 1 - (w / (2 sinh(w / 2)))^2, from 0 to 1, rising in |w|."""
    w = as_i(w)
    lo = np.where(
        (w.lo <= 0) & (w.hi >= 0), 0.0, np.minimum(abs(w.lo), abs(w.hi))
    )
    hi = np.maximum(abs(w.lo), abs(w.hi))
    lo = np.minimum(lo, 1e6)
    top = np.minimum(hi, 1e6)
    a, b = I(lo).sq() * _m1_at(lo), I(top).sq() * _m1_at(top)
    return I(a.lo, np.where(hi > 1e6, 1.0, b.hi)).meet(I(0.0, 1.0))


def total(x):
    """The sum, with n - 1 roundings."""
    pad = 1.2e-16 * len(x.lo) * np.maximum(np.abs(x.lo), np.abs(x.hi)).sum()
    return I(x.lo.sum() - pad, x.hi.sum() + pad)


class Stretches:
    """The integrals of e^{b (t - top)} over stretches (l, r]."""

    def __init__(self, l, r, top):
        self.open = np.isneginf(l)
        self.r, self.top = r, top
        lo = np.where(self.open, r - 1.0, l)
        self.width = I(r) - lo
        self.lo = lo

    def at(self, b, first=None):
        """log of the integral of e^{b (t - top)}, the mean and the variance of t."""
        u = b * self.width
        r = I(self.r)
        # from r down: the mean is r - width m(-u), the integral e^{b r} width
        # phi1(-u)
        mean = r - self.width * m(-u)
        var = self.width.sq() * m1(u)
        log = b * (r - self.top) + (self.width * phi1_box(-u)).log()
        if self.open.any():
            k = self.open
            i = 1.0 / b
            mean = _pick(k, r - i, mean)
            var = _pick(k, i.sq(), var)
            log = _pick(k, b * (r - self.top) - b.log(), log)
        return log, mean, var


def phi1_box(u):
    return rising(phi1, as_i(u))


def _pick(k, a, b):
    return I(np.where(k, a.lo, b.lo), np.where(k, a.hi, b.hi))


class Sample:
    """x: last age seen; failed: True or False; l, r: the window of each."""

    def __init__(self, family, x, failed=True, l=0.0, r=np.inf, n=1.0):
        x, failed, l, r, n = np.broadcast_arrays(x, failed, l, r, n)
        x, l, r, n = (np.asarray(v, float) for v in (x, l, r, n))
        self.gompertz = family == "Gompertz"
        failed = np.asarray(failed, bool)
        if not (
            np.all(0 <= l)
            and np.all(l < x)
            and np.all(x <= r)
            and failed.any()
        ):
            raise ValueError("0 <= l < x <= r, and a failure")
        if np.any(np.isfinite(r) & ~failed):
            raise ValueError(
                "a running unit in a window that ends is not covered"
            )
        if not self.gompertz:
            # a Weibull is a Gompertz on the log of the age. The logs are
            # taken as the data: ages right to 16 digits
            with np.errstate(divide="ignore"):
                x, l, r = np.log(x), np.log(l), np.log(r)
        self.shut = failed & np.isfinite(r)
        self.failed, self.n = failed, n
        self.top = x.max()
        self.bottom = l.min()
        self.seen = Stretches(l, x, self.top)
        s = self.shut
        self.window = Stretches(l[s], r[s], self.top) if s.any() else None
        self.x, self.boxes = x, 0
        self.sum_x = total(I(n[failed]) * x[failed])
        self.n_open = float(n[failed & ~s].sum())

    def geometry(self, b, mid):
        """Everything over a box of b: sharper by the values at its middle."""

        def one(st):
            log, mean, var = st.at(b)
            if mid is not None:
                l0, m0, _ = st.at(I(mid))
                step = b - mid
                log = log.meet(l0 + mean * step - self.top * step)
                mean = mean.meet(m0 + var * step)
            return log, mean, var

        def pooled(st, at):
            # the sum over the rows seen, and its mean and variance
            log, mean, var = at
            up = float(log.hi.max())
            w = I(self.n) * (log - up).exp()
            size = total(w)
            w = w / size
            m0 = total(w * mean)
            return size.log() + up, m0, total(w * (var + (mean - m0).sq()))

        L, M, V = pooled(self.seen, one(self.seen))
        if mid is not None:
            l0, m0, _ = pooled(self.seen, self.seen.at(I(mid)))
            M = M.meet(m0 + V * (b - mid))
            L = L.meet(l0 + (M - self.top) * (b - mid))
        if self.window is None:
            return None, M, V
        log, mean, var = one(self.window)
        size = log - L
        if mid is not None:
            size = size.meet(
                self.window.at(I(mid))[0] - l0 + (mean - M) * (b - mid)
            )
        return (size.exp(), mean, mean - M, var, var - V), M, V

    def rows(self, geo, c):
        """The slopes and second slopes in (b, c), c = theta times the sum."""
        window, M, V = geo
        ns = I(self.n[self.shut])
        la, laa, lab = I(-1.0), I(0.0), I(0.0)
        lb, lbb = self.sum_x - self.n_open * M, -self.n_open * V
        if self.n_open:
            la = la + self.n_open / c
            laa = laa - self.n_open / c.sq()
        if window is not None:
            D, mean, d, var, e = window
            w = c * D
            p, x = psi(w), chi(w)
            if c.lo > 0:
                # D m(-w) = psi / c, which hardly moves with D where w is large
                la = la + total(ns * p) / c
                laa = laa - total(ns * x) / c.sq()
                lab = lab + total(ns * d * (p - x)) / c
            else:
                low, bend = m(-w), m1(w)
                la = la + total(ns * D * low)
                laa = laa - total(ns * D.sq() * bend)
                lab = lab + total(ns * D * d * (low - w * bend))
            lb = lb - total(ns * mean) + total(ns * d * p)
            lbb = (
                lbb
                - total(ns * var)
                + total(ns * ((d.sq() + e) * p - d.sq() * x))
            )
        return la, lb, laa, lab, lbb

    def guess(self, b):
        """The root in c at b, by plain halving; what is used is checked."""
        window, _, _ = self.geometry(I(b), None)
        ns = self.n[self.shut]

        def f(c):
            v = -1.0 + (self.n_open / c if self.n_open else 0.0)
            if window is not None:
                u = -c * window[0].lo
                small = np.abs(u) < 1e-3
                k = np.where(small, 1.0, np.clip(u, -700, 700))
                q = np.where(small, 0.5 + u / 12, 1 / -np.expm1(-k) - 1 / k)
                q = np.where(u < -700, -1 / np.where(small, 1.0, u), q)
                v += (ns * window[0].lo * q).sum()
            return v

        hi = 1.0
        while f(hi) > 0:
            hi *= 2
            if hi > 1e300:
                raise NotSettled("no best rate found")
        if self.n_open or f(1e-9) > 0:
            lo = hi
            while f(lo) < 0:
                lo /= 2
        else:
            lo = -1.0
            while f(lo) < 0:
                lo *= 2
                if lo < -1e300:
                    raise NotSettled("no best rate found")
        for _ in range(48):
            c = (lo + hi) / 2
            lo, hi = (c, hi) if f(c) > 0 else (lo, c)
        return c

    def slope(self, b, bend=False):
        """c, g and, if asked, g' over a box of b; None: no best rate there."""
        self.boxes += 1
        u, v = float(b.lo), float(b.hi)
        mid = (u + v) / 2
        geo = self.geometry(b, mid if v > u else None)
        if not self.n_open and self.rows(geo, I(0.0))[0].hi < 0:
            return None
        c0 = self.guess(mid)
        reach = 1e-9 * abs(c0) + 1e-12
        if v > u:
            # how far the rows, each by itself, can move the root
            middle = self.geometry(I(mid), None)
            _, _, laa, _, _ = self.rows(middle, I(c0))
            if middle[0] is not None:
                D, _, d, _, _ = middle[0]
                p, w = psi(c0 * D), c0 * D
                push = np.abs(d.lo) * np.abs((p - chi(w)).hi) * np.abs(D.hi)
                push = push / np.maximum(np.abs(w.hi), 1e-9)
                push = float((self.n[self.shut] * push).sum())
                reach += 1.1 * push / -float(laa.hi) * (v - u) / 2
        for _ in range(8):
            lo, hi = c0 - reach, c0 + reach
            if self.n_open:
                lo = max(lo, c0 / 50)
            if (
                self.rows(geo, I(lo))[0].lo > 0
                and self.rows(geo, I(hi))[0].hi < 0
            ):
                break
            reach *= 1.7
        else:
            raise NotSettled("the best rate is not enclosed")
        c = I(lo, hi)
        _, lb, laa, lab, lbb = self.rows(geo, c)
        return c, lb, (lbb + lab.sq() / (-laa)) if bend else None

    def outside(self, b, right):
        """Is g < 0 from b on (right), or g > 0 up to b? Theorem 4 (b)."""
        window, mean, _ = self.geometry(I(b), None)
        s = -self.sum_x + self.n_open * mean
        if window is not None:
            k = window[1]
            f = np.minimum if right else np.maximum
            s = s + total(
                I(self.n[self.shut]) * I(f(k.lo, mean.lo), f(k.hi, mean.hi))
            )
        return s.lo > 0 if right else s.hi < 0

    def none_below(self, b):
        """No best rate at 0 < b' <= b, for a Weibull (Theorem 4 (c))."""
        k = self.seen.open
        if self.gompertz or self.n_open or not k.any():
            return False
        st = self.window
        if st.open.any():
            return False
        at = float(self.x[k].max())
        n = float(self.n[k & (self.x == at)].sum())
        over = I(np.maximum((I(st.r) - at).hi, 0.0))
        d = b * st.width * (b * over).exp() / n
        return (total(I(self.n[self.shut]) * d) / 2.0).hi < 1

    def ends(self):
        unit = 1.0 / (self.top - self.bottom) if self.gompertz else 1.0
        b0 = -unit if self.gompertz else unit
        b1 = unit
        if not self.gompertz and np.isfinite(self.bottom):
            # a Weibull's b is above 0, and nothing runs off there
            b0 = 0.0
        for _ in range(60):
            if b0 == 0 or self.outside(b0, False) or self.none_below(b0):
                break
            b0 = 1.5 * b0 if self.gompertz else b0 / 1.5
        else:
            raise NotSettled("left end")
        for _ in range(60):
            if self.outside(b1, True):
                return b0, b1
            b1 *= 1.5
        raise NotSettled("right end")

    def count(self, limit=20000):
        """[(where, 'peak' or 'pass'), ...] of all zeros of g with c > 0."""
        b0, b1 = self.ends()
        found, stack = [], [(b0, b1)]
        while stack:
            if self.boxes > limit:
                raise NotSettled(f"{limit} boxes; the last one {stack[-1]}")
            u, v = stack.pop()
            if v - u <= 1e-13 * max(abs(u), abs(v)):
                raise NotSettled(f"slope and bend both near 0 at b = {u:g}")
            box = I(u, v)
            try:
                at = self.slope(box, True)
                if at is None:
                    continue
                c, g, g1 = at
                if c.hi <= 0 or g.lo > 0 or g.hi < 0:
                    continue
                mid = (u + v) / 2
                middle = self.slope(I(mid))
                if middle is not None:
                    near = middle[1] + g1 * (box - mid)
                    if near.lo > 0 or near.hi < 0:
                        continue
                spots = [None, None]
                if g1.lo > 0 or g1.hi < 0:
                    spots = [self.slope(I(w)) for w in (u, v)]
                if None not in spots:
                    gu, gv = (a[1] for a in spots)
                    if all(a.lo > 0 or a.hi < 0 for a in (gu, gv)):
                        if (gu.lo > 0) == (gv.lo > 0):
                            continue
                        if c.lo > 0:
                            kind = "peak" if g1.hi < 0 else "pass"
                            found.append(self._sharpen(u, v, kind))
                            continue
            except NotSettled:
                pass
            cut = u + 0.4871 * (v - u)
            stack += [(cut, v), (u, cut)]
        return sorted(found)

    def _sharpen(self, u, v, kind):
        falls = kind == "peak"
        for _ in range(40):
            w = (u + v) / 2
            g = self.slope(I(w))[1]
            if not (g.lo > 0 or g.hi < 0):
                break
            u, v = (w, v) if (g.lo > 0) == falls else (u, w)
            if v - u < 1e-9 * max(abs(u), abs(v)):
                break
        return (u, v, kind)


def say(family, *rows, **more):
    s = Sample(family, *rows, **more)
    try:
        z = s.count()
    except NotSettled as why:
        return f"{family}: not settled ({why})"
    p = [a for a in z if a[2] == "peak"]
    where = ", ".join(f"{(a + b) / 2:.7g}" for a, b, _ in p)
    return (
        f"{family}: exactly {len(p)} peak(s)"
        + (f" at b = {where}" if p else "")
        + f"; {s.boxes} evaluations of the slope"
    )


if __name__ == "__main__":
    for last in (50, 60, 70):
        x = [1, 2, 2, 6, 19, 21, 28, last]
        print(x, "truncated at 200")
        for family in ("Gompertz", "Weibull"):
            print("  ", say(family, x, r=200))
    x = [1, 2, 2, 6, 19, 21, 28, 50]
    r = [40, 60, 200, 200, 90, 200, 45, 200]
    print(x, "truncated at", r)
    for family in ("Gompertz", "Weibull"):
        print("  ", say(family, x, r=r))
    x, l = x + [30, 60], [0, 0, 1, 0, 5, 10, 0, 20, 0, 25]
    f = [True] * 8 + [False] * 2
    r = r + [np.inf] * 2
    print("the same, some seen late, and two units still running at 30 and 60")
    for family in ("Gompertz", "Weibull"):
        print("  ", say(family, x, f, l, r))
    sys.exit(0)
