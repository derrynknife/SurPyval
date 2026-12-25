"""Complete data: whether a GeneralizedGamma has a best answer, with a proof
for every parameter value.

For Q > 0 write beta = 1/b, and let the log ages y be standardised (mean 0,
variance 1, both weighted by n). The best location and shape are found by hand
(README, section 2), and the highest L a unit at a given beta is

    p(beta) = log beta + H(D(beta)),   D(beta) = log mean e^{beta y},
    H(D) = max over k of h(k) - k D,   h(k) = k log k - k - log Gamma(k).

Any k gives a member, so log beta + h(k) - k D(beta) is a value some member
has: that is how "yes" is shown. For "no": D rises with beta and H falls with
D, so on [b1, b2] no member is above log b2 + H(D(b1)). Near 0 there is a bound
of its own, and past beta_T none is above B. Q < 0 is the same for -y.

Repaired after a second reading (25 December): the first version took "yes"
from H, an upper bound, and lost digits in h(k) for large k and in D for small
beta. Now:

- h and h' come from Stirling's series for k >= 20, and D from centred values
  with a series for e^t - 1 - t, so each keeps its digits to a few units in
  the last place.
- The root of h'(k) = D lies between 1/(2D) and 1/D (as 1/(2k) < h'(k) < 1/k),
  and bisection keeps a bracket [k1, k2] whose ends have the right signs. Then
  H(D) <= h(k1) - k1 D + (h'(k1) - D)(k2 - k1), since h(k) - k D is concave in k
  and its slope changes sign inside the bracket.
- Every claim has to clear B by MARGIN a unit, far above the rounding of terms
  of size 50 or less; otherwise the answer is None.

Second reading of the repair (25 December): the logs are taken from the
youngest age, log1p((x - m) / m), as log(x) of ages close together for their
size lost digits before any margin applied (a wrong "no" on seven failures at
1.7e9), and a cell whose bound is nan is kept, not dropped.
"""
import numpy as np
from scipy.special import digamma, gammaln, polygamma

EULER = 0.5772156649015329
#: What a claim has to clear B by, a unit
MARGIN = 1e-10
#: Relative rounding allowed for in D when it is bounded from below
D_ROUND = 1e-13


def h(k):
    """k log k - k - log Gamma(k), with its digits for large k."""
    k = np.asarray(k, float)
    big = k >= 20
    kb = np.where(big, k, 20.0)
    series = 0.5 * np.log(kb / (2 * np.pi)) - 1 / (12 * kb) + 1 / (360 * kb**3) - 1 / (1260 * kb**5) + 1 / (1680 * kb**7)
    ks = np.where(big, 1.0, k)
    direct = ks * np.log(ks) - ks - gammaln(ks)
    return np.where(big, series, direct)


def dh(k):
    """h'(k) = log k - digamma(k), with its digits for large k."""
    k = np.asarray(k, float)
    big = k >= 20
    kb = np.where(big, k, 20.0)
    series = 1 / (2 * kb) + 1 / (12 * kb**2) - 1 / (120 * kb**4) + 1 / (252 * kb**6) - 1 / (240 * kb**8)
    ks = np.where(big, 1.0, k)
    return np.where(big, series, np.log(ks) - digamma(ks))


def bracket(D):
    """[k1, k2] about the root of h'(k) = D, with h'(k1) >= D >= h'(k2)."""
    D = np.asarray(D, float)
    lo, hi = np.log(0.5 / D), np.log(1 / D)
    for _ in range(64):
        mid = (lo + hi) / 2
        above = dh(np.exp(mid)) >= D
        lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
    return np.exp(lo), np.exp(hi)


def H_up(D):
    """An upper bound for H(D)."""
    k1, k2 = bracket(D)
    return h(k1) - k1 * D + np.maximum(dh(k1) - D, 0) * (k2 - k1)


def member(D):
    """The value h(k) - k D of an actual shape k, and that k: at most H(D)."""
    k1, _ = bracket(D)
    return h(k1) - k1 * D, k1


def _phi(t):
    """e^t - 1 - t, with its digits for small t."""
    small = np.abs(t) < 0.1
    ts = np.where(small, t, 0.0)
    series = ts**2 * (1 / 2 + ts * (1 / 6 + ts * (1 / 24 + ts * (1 / 120 + ts * (1 / 720 + ts * (1 / 5040 + ts * (1 / 40320 + ts / 362880)))))))
    return np.where(small, series, np.expm1(t) - t)


def D_of(y, w, beta):
    """log of the w-weighted mean of e^{beta y}, y centred; for many beta."""
    beta = np.atleast_1d(np.asarray(beta, float))
    t = np.multiply.outer(beta, y)
    top = t.max(1)
    small = top < 1
    with np.errstate(over="ignore", invalid="ignore"):
        D_small = np.log1p((_phi(np.where(small[:, None], t, 0.0)) * w).sum(1))
        D_big = top + np.log((np.exp(t - top[:, None]) * w).sum(1))
    return np.where(small, D_small, D_big)


def _standard(x, n):
    # From the youngest age, so that each log keeps its digits relative to
    # its own size: log(x) of ages close together for their size (Unix
    # times) lost them before the margin applied (the second reading)
    x = np.asarray(x, float)
    y = np.log1p((x - x.min()) / x.min())
    w = np.ones(len(y)) if n is None else np.asarray(n, float)
    w = w / w.sum()
    y = y - (w * y).sum()
    s = np.sqrt((w * y * y).sum())
    return y / s, w, s


def decide(x, n=None, cells=200000, budget_cells=8192):
    """Whether the GeneralizedGamma has a best answer on failures at the ages
    x (with counts n): True, False, or None where it can't tell within the
    budget (near a tie, say). Also B a unit, the best member found a unit, the
    cells used, and the branch and (beta, k) of that member.
    """
    y, w, scale = _standard(x, n)
    N = 1.0  # all is a unit, as w sums to 1
    R = np.ptp(y)
    B = -np.log(min(y.max(), -y.min())) - 1
    normal = -0.5 * np.log(2 * np.pi) - 0.5  # the member at Q = 0
    best = (normal, 0, 0.0, np.inf)
    todo = []
    for sign in (1, -1):
        v = sign * y
        up = v.max()
        share = w[v == up].sum() / N  # the units at the highest y
        last = (np.log(1 / share) + EULER + 1.7811 / share) / up * (1 + 1e-12) + 1e-9
        grid = np.linspace(0, last, 65)
        todo.append((sign, v, grid[:-1], grid[1:]))
        b = grid[1:]
        m, k = member(D_of(v, w, b))
        p = np.log(b) + m
        i = np.argmax(p)
        if p[i] > best[0]:
            best = (p[i], sign, b[i], k[i])
    used = 0
    while todo and used < cells:
        if best[0] > B + MARGIN:
            return True, B, best, used
        nxt = []
        for sign, v, lo, hi in todo:
            used += len(lo)
            # near 0 the tilted variance is at least e^{-beta R}: section 2
            near = normal + hi * R / 2
            with np.errstate(divide="ignore", invalid="ignore"):
                Dlo = np.where(lo > 0, D_of(v, w, np.where(lo > 0, lo, 1.0)) * (1 - D_ROUND), 1.0)
                U = np.log(hi) + H_up(Dlo)
            U = np.where(lo > 0, np.minimum(U, near), near)
            keep = ~(U < B - MARGIN)  # (a nan ceiling keeps its cell)
            lo, hi = lo[keep], hi[keep]
            if not len(lo):
                continue
            mid = (lo + hi) / 2
            m, k = member(D_of(v, w, mid))
            p = np.log(mid) + m
            i = np.argmax(p)
            if p[i] > best[0]:
                best = (p[i], sign, mid[i], k[i])
            if len(lo) > budget_cells:
                return None, B, best, used
            nxt.append((sign, v, np.r_[lo, mid], np.r_[mid, hi]))
        todo = nxt
    if todo:
        return None, B, best, used
    return (False if best[0] < B - MARGIN else None), B, best, used


def exact_member(x, n, sign, beta, k, dps=50):
    """L a unit, in `dps` digits, of the member at (sign, beta, k) with its best
    location, on the standardised log ages: what decide() claimed for it."""
    import mpmath as mp

    mp.mp.dps = dps
    y = [mp.log(mp.mpf(float(v))) for v in x]
    w = [mp.mpf(1)] * len(y) if n is None else [mp.mpf(float(v)) for v in n]
    W = sum(w)
    w = [v / W for v in w]
    mean = sum(a * b for a, b in zip(w, y))
    s = mp.sqrt(sum(a * (b - mean) ** 2 for a, b in zip(w, y)))
    v = [sign * (b - mean) / s for b in y]
    beta, k = mp.mpf(float(beta)), mp.mpf(float(k))
    D = mp.log(sum(a * mp.exp(beta * b) for a, b in zip(w, v)))
    return float(mp.log(beta) + k * mp.log(k) - k - mp.loggamma(k) - k * D)


if __name__ == "__main__":
    import collections
    import time

    print("2 failures:", decide([1, np.e])[0])
    # the second reader's near tie: the best is the Normal, 1.69e-7 below B
    for v in (0.21882505980238395, 0.21882406980238395, 0.21882415980238396):
        d = decide(np.exp([-1, -0.5, -v, v, 0.5, 1]))
        print("near tie, v =", v, "->", d[0], "best - B =", d[2][0] - d[1], "cells", d[3])
    C, t0 = collections.Counter(), time.time()
    for t in np.linspace(0, 1, 1001):
        C[3, str(decide(np.exp([0, t, 1]))[0])] += 1
    for size in (4, 5, 6, 8, 10, 15, 20, 30, 50, 100):
        for seed in range(200):
            C[size, str(decide(np.exp(np.random.default_rng([size, seed]).normal(size=size)))[0])] += 1
    print(dict(C), round(time.time() - t0, 1), "s")
