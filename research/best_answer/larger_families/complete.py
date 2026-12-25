"""Complete data: whether a GeneralizedGamma has a best answer, with a proof
for every parameter value (rounding aside).

For Q > 0 write beta = 1/b. The best m and k are found by hand (README), and
the highest L a unit at a given beta is

    log beta + H(D(beta)),   D(beta) = log mean e^{beta y} - beta mean y,
    H(D) = max over k of h(k) - k D,   h(k) = k log k - k - log Gamma(k).

D rises with beta and H falls with D, so on [b1, b2] no member is above
log b2 + H(D(b1)). Near 0 and past beta_T there are bounds of their own.
Q < 0 is the same for -y.
"""
import numpy as np
from scipy.special import digamma, gammaln, polygamma

EULER = 0.5772156649015329


def H(D):
    """An upper bound for H(D), and H to rounding: h'(k) = log k - digamma(k)
    falls with k, and k is taken a hair above the root."""
    D = np.asarray(D, float)
    k = np.where(D < 1, 0.5 / D, 1 / D)
    for _ in range(60):
        f = np.log(k) - digamma(k) - D
        k = np.maximum(k - f / (1 / k - polygamma(1, k)), k / 4)
        if np.abs(f).max() < 1e-15 + 1e-13 * np.abs(D).max():
            break
    k = k * (1 + 1e-9)
    d = np.minimum(np.log(k) - digamma(k), D)
    return k * np.log(k) - k - gammaln(k) - k * d


def _D(y, b):
    z = np.multiply.outer(b, y - y.max())
    return np.log(np.exp(z).mean(-1)) + b * (y.max() - y.mean())


def decide(y, gap=1e-9, cells=200000):
    """(True or False, B, best member) a unit, on the log age; None where the
    best member and B are closer than ``gap``."""
    y = np.asarray(y, float)
    y = (y - y.mean()) / y.std()
    n, R = len(y), np.ptp(y)
    B = -np.log(min(y.max(), -y.min())) - 1
    normal = -0.5 * np.log(2 * np.pi) - 0.5  # the member at Q = 0
    top, at = normal, 0.0
    todo = []
    for sign in (1, -1):
        w = sign * y
        up, ties = w.max(), (w == w.max()).sum()
        last = (np.log(n / ties) + EULER + 1.7811 * n / ties) / up + 1e-6
        grid = np.linspace(0, last, 65)
        todo.append((w, grid[:-1], grid[1:]))
        v = np.log(grid[1:]) + H(_D(w, grid[1:]))
        i = v.argmax()
        if v[i] > top:
            top, at = v[i], sign * grid[1:][i]
    used = 0
    while todo and used < cells:
        if top >= B + gap:
            return True, B, top, used
        nxt = []
        for w, lo, hi in todo:
            used += len(lo)
            # near 0 the tilted variance is at least e^{-beta R}
            near = normal + hi * R / 2
            with np.errstate(divide="ignore", invalid="ignore"):
                U = np.log(hi) + H(np.where(lo > 0, _D(w, lo), 1.0))
            U = np.where(lo > 0, np.minimum(U, near), near)
            keep = U >= B - (0 if top < B - gap else gap)
            lo, hi = lo[keep], hi[keep]
            if not len(lo):
                continue
            mid = (lo + hi) / 2
            v = np.log(mid) + H(_D(w, mid))
            if v.max() > top:
                top = v.max()
            if len(lo) > 4096:
                return None, B, top, used
            nxt.append((w, np.r_[lo, mid], np.r_[mid, hi]))
        todo = nxt
    return (False if not todo and top < B else None), B, top, used


if __name__ == "__main__":
    import collections
    import time

    from decide import generalized_gamma

    print("2 failures:", decide([0, 1]))
    C, t0 = collections.Counter(), time.time()
    for t in np.linspace(0, 1, 1001):
        C[3, str(decide([0, t, 1])[0])] += 1
    for n in (4, 5, 6, 8, 10, 15, 20, 30, 50, 100):
        for seed in range(200):
            C[n, str(decide(np.random.default_rng([n, seed]).normal(size=n))[0])] += 1
    print(dict(C), round(time.time() - t0, 1), "s")
    bad = 0
    for seed in range(24):
        rng = np.random.default_rng([7, seed])
        y = np.round(rng.normal(size=int(rng.integers(3, 25))), 1)
        if np.ptp(y) == 0:
            continue
        g = generalized_gamma((y, y, np.ones(len(y))))
        d = decide(y)
        bad += d[0] is not None and g["exists"] is not None and d[0] != g["exists"]
    print("against the profile search: 24 samples, disagree", bad)
