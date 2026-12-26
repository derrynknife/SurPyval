"""Theorem 31 of docs/proofs/counts.rst: two local maxima of a proportional
odds model of a DiscreteWeibull, by interval arithmetic.

Around each point a cube is taken on which the matrix of second derivatives,
enclosed, is negative definite with every eigenvalue below -m. So the
log-likelihood is strictly concave on the cube. With a slope of length g at the
middle, it is below its value there at every distance above 2 g / m. Where that
is less than half the side there is a highest point inside, and it is a local
maximum. Then a ceiling on the value of the lower one and a floor under that of
the higher one show that they are two."""

from mpmath import iv, mp, mpf

iv.dps = mp.dps = 40
N = 3


class Jet:
    """A value with its slopes and second derivatives, all intervals."""

    def __init__(self, f, g=None, h=None):
        self.f = iv.mpf(f)
        self.g = g or [iv.mpf(0)] * N
        self.h = h or [[iv.mpf(0)] * N for _ in range(N)]

    def through(self, f, d, dd):
        """A function of this, by its value and two derivatives."""
        return Jet(
            f,
            [d * a for a in self.g],
            [
                [
                    d * self.h[i][j] + dd * self.g[i] * self.g[j]
                    for j in range(N)
                ]
                for i in range(N)
            ],
        )

    def __add__(self, other):
        other = other if isinstance(other, Jet) else Jet(other)
        return Jet(
            self.f + other.f,
            [a + b for a, b in zip(self.g, other.g)],
            [[a + b for a, b in zip(*r)] for r in zip(self.h, other.h)],
        )

    def times(self, c):
        return self.through(self.f * c, iv.mpf(c), iv.mpf(0))

    def exp(self):
        e = iv.exp(self.f)
        return self.through(e, e, e)

    def log(self):
        return self.through(iv.log(self.f), 1 / self.f, -1 / self.f**2)


def odds(at, k, z):
    """The odds of failing by the count k: exp(beta z) (exp(H) - 1)."""
    a, b, beta = at
    H = (a + b.times(iv.log(k))).exp()
    return (beta.times(z) + (H.exp() + -1).log()).exp()


def log_likelihood(at):
    z = [iv.mpf(v) / 10 for v in (29, 27, 21, 23)]

    def log_sf(w):
        return (w + 1).log().times(-1)

    # found failed by 4: O / (1 + O)
    one = odds(at, 4, z[0])
    total = one.log() + log_sf(one)
    # failed on 7: 1 / (1 + O(6)) - 1 / (1 + O(7))
    w6, w7 = odds(at, 6, z[1]), odds(at, 7, z[1])
    total = total + (w7 + w6.times(-1)).log() + log_sf(w6) + log_sf(w7)
    # running at 3, and found failed by 7
    total = total + log_sf(odds(at, 3, z[2]))
    four = odds(at, 7, z[3])
    return total + four.log() + log_sf(four)


def jets(point, half):
    out = []
    for i, p in enumerate(point):
        g = [iv.mpf(int(i == j)) for j in range(N)]
        out.append(Jet(iv.mpf([mpf(p) - half, mpf(p) + half]), g))
    return out


def top(x):
    return mpf(x.b)


def bottom(x):
    return mpf(x.a)


def polished(point):
    """The point, by Newton's method in plain numbers."""
    from mpmath import lu_solve, matrix

    x = [mpf(p) for p in point]
    for _ in range(30):
        here = log_likelihood(jets(x, mpf(0)))
        g = matrix([(bottom(v) + top(v)) / 2 for v in here.g])
        H = matrix([[(bottom(v) + top(v)) / 2 for v in row] for row in here.h])
        x = [a - b for a, b in zip(x, lu_solve(H, g))]
    return x


def enclosed(point, half):
    """The value at the middle, and that a local maximum is in the cube."""
    H = log_likelihood(jets(point, mpf(half))).h
    # -H - m I has positive leading minors: every eigenvalue is below -m
    m = mpf("1e-4")
    A = [[-H[i][j] - (m if i == j else 0) for j in range(N)] for i in range(N)]
    two = A[0][0] * A[1][1] - A[0][1] * A[1][0]
    three = (
        A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
        - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
        + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])
    )
    assert min(bottom(A[0][0]), bottom(two), bottom(three)) > 0, "not concave"
    here = log_likelihood(jets(point, mpf(0)))
    g = mp.sqrt(sum(max(abs(bottom(v)), abs(top(v))) ** 2 for v in here.g))
    assert 2 * g / m < mpf(half), "the slope is not small enough"
    # over the cube no value is above f + g^2 / (2 m)
    return bottom(here.f), top(here.f) + g**2 / (2 * m)


if __name__ == "__main__":
    for start in (
        ("-6.4557", "3.7242", "0.1422"),
        ("-16.3965", "5.1392", "3.2229"),
    ):
        point = polished(start)
        low, high = enclosed(point, "1e-10")
        print(
            [mp.nstr(p, 10) for p in point],
            mp.nstr(low, 12),
            mp.nstr(high, 12),
        )
