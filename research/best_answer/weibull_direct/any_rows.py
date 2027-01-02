"""Is a place near enough to a peak of a Weibull's likelihood, for any rows in
any windows? The test of docs/proofs/weibull_direct_any.rst.

    python any_rows.py      a look for mistakes, and how near is near. No proof
"""

import math

import numpy as np

INF = np.inf
#: What the second and third slope of log(1 - e^{-z}) in log z are at most
C2, C3 = 0.42, 0.43


def _stretch(b, p, q):
    """For each stretch of log age: the log of the integral of e^{b t}, and
    the mean and the variance of t under it. p can be minus infinity."""
    v = b * (q - p)
    out = np.zeros((3, len(q)))
    near = v < 1e-2
    w = np.where(near | np.isinf(v), 1.0, v)
    end = np.where(np.isinf(v), 0.0, np.exp(-w))
    out[0] = b * q + np.log((1 - end) / b)
    out[1] = q - (1 / b - np.where(np.isinf(v), 0.0, w * end / (1 - end)) / b)
    half = np.where(np.isinf(v), 0.0, (w / 2 / np.sinh(w / 2)) ** 2)
    out[2] = (1 - half) / b**2
    if near.any():
        n, x = near, v[near]
        length = (q - p)[near]
        out[0, n] = b * q[n] + np.log(length * -np.expm1(-x) / x)
        out[1, n] = q[n] - length * (0.5 - x / 12 + x**3 / 720)
        out[2, n] = length**2 * (1 / 12 - x * x / 240 + x**4 / 6048)
    return out


class Rows:
    """``n`` units failed in (start, end], start == end for an exact failure,
    seen because they did so in (entry, close]; ages, 0 and infinity allowed.
    A place is ``(b, f)``: the hazard e^{f + b t} on the log age t, whose
    density is meant."""

    def __init__(self, start, end, entry=0.0, close=INF, n=1.0):
        z = np.broadcast_arrays(start, end, entry, close, n)
        s, e, l, c, n = (np.array(v, float).ravel() for v in z)
        self.exact, self.ages = s == e, s
        parts = []
        # what a row adds is, by stretches: - z, log(1 - e^-z), and less that
        for kind, p, q, some in (
            (0, l, s, s > l),
            (1, s, e, (s < e) & np.isfinite(e)),
            (2, l, c, np.isfinite(c)),
        ):
            for i in np.flatnonzero(some):
                parts.append((kind, p[i], q[i], n[i]))
        kind, p, q, m = (np.array(v, float) for v in zip(*parts))
        with np.errstate(divide="ignore"):
            self.p, self.q = np.log(p), np.log(q)
        self.kind, self.m = kind.astype(int), m
        self.t, self.n = np.log(s[self.exact]), n[self.exact]

    def look(self, b, f):
        """The value, the slope, the matrix of second slopes, and what the
        test needs."""
        L, mean, var = _stretch(b, self.p, self.q)
        z = np.exp(np.minimum(L + f, 600))
        y = np.maximum(z, 1e-8)
        eta = np.where(z < 1e-8, 1 - z / 2, y / np.expm1(np.minimum(y, 700)))
        g1 = np.where(self.kind == 0, -z, eta)
        g2 = np.where(
            self.kind == 0,
            -z,
            np.where(z < 1e-5, -z / 2, eta * (1 - z - eta)),
        )
        g0 = np.where(self.kind == 0, -z, np.log(-np.expm1(-y)))
        g0 = np.where((self.kind > 0) & (z < 1e-8), L + f, g0)
        sign = np.where(self.kind == 2, -1.0, 1.0) * self.m
        value = sign @ g0 + self.n @ (f + b * self.t)
        slope = np.array(
            [
                sign @ (g1 * mean) + self.n @ self.t,
                sign @ g1 + self.n.sum(),
            ]
        )
        bb = sign @ (g2 * mean**2 + g1 * var)
        bf, ff = sign @ (g2 * mean), sign @ g2
        return value, slope, np.array([[bb, bf], [bf, ff]]), (L, mean)

    def third(self, b, f, J, rest, rho):
        """A number that the third slope along any direction of the length 1
        does not pass in the ball of the radius rho about (b, f)."""
        L, mean = rest
        inv = np.linalg.inv(J)
        B = math.sqrt(inv[0, 0])
        low = b - rho * B
        if low <= 0:
            return INF
        var = _stretch(low, self.p, self.q)[2]
        a = np.sqrt(inv[0, 0] * mean**2 + 2 * inv[0, 1] * mean + inv[1, 1])
        a = a + rho * B * B * var
        second = B * B * var
        three = B**3 * np.minimum(self.q - self.p, 2 / low) * var
        with np.errstate(over="ignore"):
            up = np.exp(np.minimum(L + f + rho * a, 700))
            down = np.exp(np.minimum(L + f - rho * a, 700))
        e = down / np.expm1(np.clip(down, 1e-12, 700))
        e = np.where(down < 1e-12, 1.0, e)
        c2 = np.where(down > 1.6, np.minimum(C2, e * down), C2)
        c3 = np.where(down > 2.9, np.minimum(C3, e * down**2), C3)
        zero = self.kind == 0
        w1, w2, w3 = (np.where(zero, up, v) for v in (e, c2, c3))
        # (for a small z the two slopes are at most as large as z)
        w2, w3 = np.minimum(w2, up), np.minimum(w3, up)
        terms = w3 * a**3 + 3 * w2 * a * second + w1 * three
        return float(self.m @ terms)

    def test(self, b, f):
        """``(q, step, J)``: q = Lambda |step|, or infinity."""
        _, slope, H, rest = self.look(b, f)
        J = -H
        if not (J[0, 0] > 0 and np.linalg.det(J) > 0):
            return INF, None, J
        step = np.linalg.solve(J, slope)
        size = math.sqrt(step @ J @ step)
        return self.third(b, f, J, rest, 2 * size) * size, step, J


def third_slopes(many=400):
    """The bound of Theorem 2 against slopes by differences, on random rows,
    places, directions and points of the ball."""
    g, worst = np.random.default_rng(24076), 0.0
    done = 0
    while done < many:
        k = int(g.integers(2, 9))
        ages = np.sort(np.exp(g.normal(0, 1, (k, 4))), axis=1)
        entry, start, end, close = ages.T
        entry = np.where(g.random(k) < 0.5, 0.0, entry)
        close = np.where(g.random(k) < 0.4, INF, close)
        kind = g.integers(4, size=k)
        end = np.where(kind == 0, start, np.where(kind == 1, close, end))
        start = np.where(kind == 2, entry, start)
        some = Rows(start, end, entry, close, g.integers(1, 30, k))
        b, f = np.exp(g.normal(0, 0.7)), g.normal(0, 1)
        _, _, H, rest = some.look(b, f)
        J = -H
        if not (J[0, 0] > 0 and np.linalg.det(J) > 1e-9 * J[0, 0] ** 2):
            continue
        root = np.linalg.inv(np.linalg.cholesky(J)).T
        rho = 0.5 * b / math.sqrt(np.linalg.inv(J)[0, 0]) * g.random()
        bound = some.third(b, f, J, rest, rho)
        for _ in range(4):
            v, u = g.normal(size=(2, 2))
            v, u = root @ v / np.hypot(*v), root @ u / np.hypot(*u)
            at = np.array([b, f]) + rho * g.random() * u
            e = 1e-3 / (1 + np.max(np.abs(v)))
            two = [v @ some.look(*(at + s * e * v))[2] @ v for s in (-1, 1)]
            worst = max(worst, abs(two[1] - two[0]) / (2 * e) / bound)
        done += 1
    print("third slopes over their bound, at most:", worst)


def three_peaks(many=12):
    """200 units with three peaks; with 23 for ``many`` two of them, the
    lowest and the pass by it, are about to meet, and with 23.5 have met."""
    return Rows(
        [0, 0, 0, 0, 5, 5, 5, 10],
        [5, 10, 10, 150, 250, 250, INF, INF],
        [0, 0, 0, 0, 0, 2, 2, 2],
        [600, 30, 600, 600, 600, INF, INF, INF],
        [2, 20, 4, 60, many, 7, 65, 30],
    )


def best_f(rows, b):
    """The best second number at ``b``, by halving, and the value."""
    low, high = -80.0, 20.0
    for _ in range(80):
        f = (low + high) / 2
        up = rows.look(b, f)[1][1] > 0
        low, high = (f, high) if up else (low, f)
    return f, rows.look(b, f)[0]


def told(rows, params, places=()):
    """At each peak: how far from it a place can be, in standard errors and in
    the worst of 24 directions, and pass; and q along the steps from there."""
    places = [
        *((b, math.log(b) - b * math.log(a)) for a, b in params),
        *places,
    ]
    for b, f in places:
        for _ in range(30):
            _, step, _ = rows.test(b, f)
            if step is None:
                print("no peak by", b)
                break
            b, f = b + step[0], f + step[1]
        else:
            best, top = np.array([b, f]), rows.look(b, f)[0]
            J = -rows.look(b, f)[2]
            root = np.linalg.inv(np.linalg.cholesky(J)).T
            far = []
            for turn in np.linspace(0, 2 * np.pi, 24, endpoint=False):
                way = root @ [math.cos(turn), math.sin(turn)]
                t = 1e-9
                while True:
                    at = best + 1.1 * t * way
                    if at[0] <= 0 or rows.test(*at)[0] > 0.25:
                        break
                    t *= 1.1
                far.append((t, tuple(way)))
            t, way = min(far)
            qs, at = [], best + 0.9 * t * np.array(way)
            for _ in range(5):
                q, step, _ = rows.test(*at)
                qs.append(q)
                at = at + step
            print(
                f"peak at the shape {b:.6g}, scale"
                f" {math.exp((math.log(b) - f) / b):.6g}, value {top:.5f}:"
                f" passes up to {t:.2g} standard errors away",
                "| q along the steps:",
                *(f"{q:.1e}" for q in qs),
            )


if __name__ == "__main__":
    z = np.exp(np.linspace(-12, 4, 400001))
    e = z / np.expm1(z)
    g2 = e * (1 - z - e)
    g3 = g2 * (1 - z - 2 * e) - e * z
    print("largest second and third slope:", abs(g2).max(), abs(g3).max())
    print("over z:", (abs(g2) / z).max(), (abs(g3) / z).max())
    third_slopes()
    told(three_peaks(), ((36.23, 0.906), (679.5, 0.1289), (11.236, 4.578)))
    print("two that nearly meet:")
    for many, b in ((20, 0.195), (22, 0.219), (23, 0.239)):
        rows = three_peaks(many)
        # along the curve: the peak by b
        grid = np.linspace(b - 0.015, b + 0.015, 601)
        ridge = [best_f(rows, v) for v in grid]
        i = int(np.argmax([v[1] for v in ridge[:]]))
        i = next(
            (
                j
                for j in range(1, 600)
                if ridge[j][1] > max(ridge[j - 1][1], ridge[j + 1][1])
            ),
            i,
        )
        print(many, end=": ")
        told(rows, (), [(grid[i], ridge[i][0])])
    rows = three_peaks(23.5)
    grid = np.geomspace(0.15, 0.4, 2000)
    q = [rows.test(v, best_f(rows, v)[0])[0] for v in grid]
    print("met (23.5), the least q on the curve, 0.15 to 0.4:", min(q))
