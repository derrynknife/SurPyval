"""The best Weibull shape with late entry, for docs/proofs/weibull_direct_late.rst.

python late.py      a look for mistakes in Lemmas 1, 2 and Theorems 2 to 4. No proof
"""

import math

import numpy as np

_X, _W = np.polynomial.legendre.leggauss(24)
_X, _W = (_X + 1) / 2, _W / 2


class Watched:
    """Rows on log ages less the mean of the failures': ``n`` units watched
    from ``low`` (minus infinity from the start) to ``u``, and failed or not.
    """

    def __init__(self, x, failed, entry=0.0, n=1.0):
        x, failed, entry, n = np.broadcast_arrays(x, failed, entry, n)
        n, failed = n.astype(float), failed.astype(bool)
        with np.errstate(divide="ignore"):
            u, low = np.log(x), np.log(entry)
        r = n * failed
        mean = (r @ u) / r.sum()
        self.u, self.low, self.n, self.r = u - mean, low - mean, n, r.sum()
        self.M, late = self.u.max(), np.isfinite(self.low)
        self.n0 = n[~late].sum()
        alpha = min(self.u.min(), self.low[late].min(initial=np.inf))
        self.R, self.N = self.M - alpha, n.sum()

    def look(self, b):
        """:meth:`look3` without the last."""
        return self.look3(b)[:3]

    def look3(self, b):
        """``I`` (less a factor), ``F`` and its two slopes: the mean, the
        variance and the third central moment of the log age under e^{b t}
        over the time watched."""
        long = np.where(np.isfinite(self.low), self.u - self.low, np.inf)
        top = b * self.u.max() if b >= 0 else 0.0
        near = b * long < 1.0
        size, one, two, three = (np.empty(len(long)) for _ in range(4))
        # from the exit back: the integral of s^k e^{-b s} from 0 to long
        s = long[near, None] * _X
        w = long[near, None] * _W * np.exp(-b * s)
        for k, out in enumerate((size, one, two, three)):
            out[near] = (w * s**k).sum(1)
        v = b * long[~near]
        end = np.where(np.isinf(v), 0.0, np.exp(-v))
        v = np.where(np.isinf(v), 0.0, v)
        size[~near] = (1 - end) / b
        one[~near] = (1 - end * (1 + v)) / b**2
        two[~near] = (2 - end * (2 + 2 * v + v * v)) / b**3
        three[~near] = (6 - end * (6 + 6 * v + 3 * v * v + v**3)) / b**4
        w = self.n * np.exp(b * self.u - top)
        all_ = w @ size
        F = (w @ (self.u * size - one)) / all_
        off = self.u - F
        var = (w @ (off**2 * size - 2 * off * one + two)) / all_
        skew = off**3 * size - 3 * off**2 * one + 3 * off * two - three
        return all_, F, var, (w @ skew) / all_

    def K(self, b):
        return self.R + (6.0 / b if self.n0 else 0.0)

    def ends(self):
        """Lemma 2, or None where there is no best shape."""
        if not self.M > 0:
            return None
        top = self.u == self.M
        a = max(self.low[top].max(), 0.0)
        many = self.n[top].sum()

        def rest(b):
            V, A = b * self.M, b * a
            return (V - 1) * math.exp(V) - (A - 1) * math.exp(A)

        high = 1.0 / self.M
        while rest(high) < self.N / many:
            high *= 2
        low = 0.0
        for _ in range(60):
            c = (low + high) / 2
            low, high = (c, high) if rest(c) < self.N / many else (low, c)
        if self.n0:
            part = math.sqrt(2 * self.n0 / (math.e * self.N)) / self.M
            return min(1 / self.R, part), high
        F = self.look(0.0)[1]
        return (-4 * F / self.R**2, high) if F < 0 else None

    def halvings(self, low, high):
        if self.n0:
            most = math.log(high / low) * (self.R * high + 6) / 0.214
        else:
            most = 4.5 * (high - low) * self.R
        return max(0, math.ceil(math.log2(most)))

    def shape(self, start=None):
        """The rule of Theorem 4: the shape, the looks up to q <= 1/4, and
        all."""
        low, high = self.ends()
        middle = (
            (lambda a, b: math.sqrt(a * b))
            if self.n0
            else (lambda a, b: (a + b) / 2)
        )
        size = (
            (lambda a, b: math.log(b / a)) if self.n0 else (lambda a, b: b - a)
        )
        b = middle(low, high) if start is None else start
        b, looks = min(max(b, low), high), 0
        while True:
            _, F, slope = self.look(b)
            looks += 1
            q = self.K(b) * abs(F) / slope
            if q <= 0.25:
                break
            was = size(low, high)
            low, high = (b, high) if F <= 0 else (low, b)
            new = b - F / slope
            good = size(low, high) <= was / 2 and low < new < high
            b = new if good else middle(low, high)
        before = looks
        while q > 1e-13 and looks < before + 8:
            b -= F / slope
            _, F, slope = self.look(b)
            looks, q = looks + 1, self.K(b) * abs(F) / slope
        return b, before, looks


def sample(g, kind, late, n):
    x = g.weibull(1.0, 40 * n) ** g.choice([0.3, 1.0, 2.5]) * 10
    if kind == 1:
        x[: 20 * n] *= 30
    if kind == 2:
        x[0] *= 1e3
    if kind == 3:
        x[0] /= 1e6
    entry = np.quantile(x, g.uniform(0, 0.7)) * g.uniform(0, 1, len(x))
    if late == "some":
        entry[g.random(len(x)) < 0.5] = 0.0
    if late == "none":
        entry[:] = 0.0
    end = np.where(g.random(len(x)) < g.uniform(0, 0.8), 1.0, np.inf)
    end = end * g.uniform(0.3, 2.0, len(x)) * np.median(x)
    keep = np.flatnonzero((x > entry) & (end > entry))[:n]
    x, entry, end = x[keep], entry[keep], end[keep]
    return np.minimum(x, end), x <= end, entry


if __name__ == "__main__":
    g = np.random.default_rng(24075)
    print(
        "entry, samples, none best | third over K F' | q1 / q^2 | error over"
        " its bound | looks to q <= 1/4: median, most, over the bound | all"
    )
    for late in ("none", "some", "all"):
        third = square = bound = over = 0.0
        looks, every, none, done = [], [], 0, 0
        for i in range(1500):
            n = int(np.exp(g.uniform(np.log(3), np.log(400))))
            x, failed, entry = sample(g, i % 4, late, n)
            if failed.sum() < 1 or len(x) < 2:
                continue
            some = Watched(x, failed, entry)
            ends = some.ends()
            if ends is None:
                none += 1
                continue
            low, high = ends
            assert some.look(low)[1] <= 1e-9 and some.look(high)[1] >= -1e-9
            done += 1
            best, before, all_ = some.shape()
            most = 2 * some.halvings(low, high) + 2
            over = max(over, before / most)
            looks.append(before)
            every.append(all_)
            for b in np.exp(g.uniform(np.log(low), np.log(high), 6)):
                e = 1e-4 * b
                a, c = some.look(b - e)[2], some.look(b + e)[2]
                _, F, slope = some.look(b)
                K = some.R + (3 / b if some.n0 else 0)
                third = max(third, abs(c - a) / (2 * e) / (K * slope))
            for e in np.exp(g.uniform(-9, 0, 4)) / some.K(best):
                b = best + e * g.choice([-1, 1])
                if b <= 0:
                    continue
                _, F, slope = some.look(b)
                q = some.K(b) * abs(F) / slope
                if q <= 0.5:
                    far = -math.log(1 - q) / some.K(b)
                    bound = max(bound, abs(b - best) / far)
                if 1e-4 < q <= 0.25:
                    b -= F / slope
                    _, F, slope = some.look(b)
                    new = some.K(b) * abs(F) / slope
                    square = max(square, new / q**2)
        print(
            late,
            done,
            none,
            "|",
            *(round(float(v), 3) for v in (third, square, bound)),
            "|",
            (np.median(looks), max(looks), round(over, 2)),
            (np.median(every), max(every)),
        )
