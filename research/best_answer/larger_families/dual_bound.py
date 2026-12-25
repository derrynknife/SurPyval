"""Checks of the dual bound (dual_bound.md).

1. The two elementary upper bounds on S_k against mpmath's incomplete gamma
   (50 digits), over a grid of shapes and points.
2. Weak duality itself: L(rho, a; k) <= D(k; lambda, mu) at random members,
   random feasible multipliers and random rows, failures and running units
   with counts.
3. Case 1 (the cut-off law at an exact failure): the bound at shapes from 0.2
   to 0.002 two ways, against the 40-digit profile of rate_at_zero.py:
   (a) the conjugates found in 50 digits by root finding;
   (b) certified: the multipliers exact (fractions), g* and the elementary
       bounds in interval arithmetic, s* by cells on which log S_k falls,
       against a lower bound of B in interval arithmetic.

Runs in about a minute.
"""

from fractions import Fraction

import mpmath as mp
import numpy as np

mp.mp.dps = 50
iv = mp.iv
iv.dps = 40


# ---------------------------------------------------------------------------
# The pieces, in 50 digits
# ---------------------------------------------------------------------------


def g(k, u):
    """log density of U = k log G, G ~ Gamma(k): u - e^(u/k) - lgG(1 + k)."""
    return u - mp.exp(u / k) - mp.loggamma(1 + k)


def S(k, u):
    """P(U > u) = Q(k, e^(u/k))."""
    return mp.gammainc(k, mp.exp(u / k), mp.inf, regularized=True)


def g_star(k, lam):
    """sup_u g(u) - lam u: k (1 - lam) (log(k (1 - lam)) - 1) - lgG(1 + k)."""
    a = k * (1 - lam)
    if a < 0:
        return mp.inf
    return (a * (mp.log(a) - 1) if a > 0 else mp.mpf(0)) - mp.loggamma(1 + k)


def s_star(k, mu):
    """sup_v log S_k(v) - mu v, for mu < 0, by root finding."""
    t = -mu
    f = lambda v: mp.log(S(k, v)) + t * v  # noqa: E731
    v0 = mp.log(t / (1 + t))  # (the optimum at k = 0)
    vs = [v0 + d for d in np.linspace(-1.5, 1.0, 251)]
    i = max(range(len(vs)), key=lambda i: f(vs[i]))
    v = mp.findroot(lambda v: mp.diff(f, v), vs[i])
    return f(v)


def D(k, ex, n, run, m, lam, mu):
    """The dual bound at shape k; ex, run the log ages; n, m their counts."""
    Ne = sum(n)
    T = sum(ni * li * yi for ni, li, yi in zip(n, lam, ex)) + sum(
        mj * uj * sj for mj, uj, sj in zip(m, mu, run)
    )
    assert abs(sum(ni * li for ni, li in zip(n, lam)) + sum(
        mj * uj for mj, uj in zip(m, mu))) < mp.mpf(10) ** -40
    if T >= 0:
        return mp.inf
    return (
        sum(ni * g_star(k, li) for ni, li in zip(n, lam))
        + sum(mj * s_star(k, uj) for mj, uj in zip(m, mu))
        + Ne * (mp.log(Ne / -T) - 1)
    )


def L(k, rho, a, ex, n, run, m):
    return sum(ni * (mp.log(rho) + g(k, rho * y - a)) for ni, y in zip(n, ex)) + sum(
        mj * mp.log(S(k, rho * s - a)) for mj, s in zip(m, run)
    )


# ---------------------------------------------------------------------------
# 1. The elementary bounds on S_k
# ---------------------------------------------------------------------------


def S_upper(k, u):
    """min of 1 - e^(u - e^(u/k)) / G(1 + k)  (any k, u) and
    k X^(k - 1) e^(-X) / G(1 + k), X = e^(u/k)  (k <= 1)."""
    G1 = mp.gamma(1 + k)
    first = 1 - mp.exp(u - mp.exp(u / k)) / G1
    if k > 1:
        return first
    X = mp.exp(u / k)
    return min(first, k * X ** (k - 1) * mp.exp(-X) / G1)


worst = mp.mpf(-1)
for k in (0.001, 0.01, 0.05, 0.2, 0.5, 1.0, 3.0):
    k = mp.mpf(k)
    for u in np.linspace(-6, 3, 91):
        u = mp.mpf(u)
        s, up = S(k, u), S_upper(k, u)
        worst = max(worst, (s - up) / s)
print(f"1. S_k <= its elementary bound everywhere: {worst < 1e-45} "
      f"(largest (S - bound) / S = {mp.nstr(worst, 3)})")


# ---------------------------------------------------------------------------
# 2. Weak duality at random members
# ---------------------------------------------------------------------------

rng = np.random.default_rng(20261225)
broken = 0
tried = 0
for trial in range(40):
    ne, nr = int(rng.integers(2, 6)), int(rng.integers(0, 4))
    ex = [mp.mpf(v) for v in np.sort(rng.uniform(0, 1, ne))]
    run = [mp.mpf(v) for v in rng.uniform(0, 1, nr)]
    n = [int(v) for v in rng.integers(1, 4, ne)]
    m = [int(v) for v in rng.integers(1, 4, nr)]
    k = mp.mpf(10 ** rng.uniform(-2, 0.5))
    # multipliers: mu <= 0, lambda <= 1 but the last, which closes the sum
    mu = [mp.mpf(-v) for v in rng.uniform(0, 2, nr)]
    lam = [mp.mpf(v) for v in rng.uniform(-1, 1, ne)]
    rest = sum(ni * li for ni, li in zip(n[:-1], lam[:-1])) + sum(
        mj * uj for mj, uj in zip(m, mu))
    lam[-1] = -rest / n[-1]
    if lam[-1] > 1:
        continue
    bound = D(k, ex, n, run, m, lam, mu)
    if not mp.isfinite(bound):
        continue
    tried += 1
    for _ in range(5):
        rho = mp.mpf(10 ** rng.uniform(-1, 1.5))
        a = rho * mp.mpf(rng.uniform(-0.5, 1.5))
        if L(k, rho, a, ex, n, run, m) > bound:
            broken += 1
print(f"2. weak duality: {broken} of {5 * tried} random members above the "
      "bound")


# ---------------------------------------------------------------------------
# 3. Case 1: failures 0, 0.4, 0.9, 1; running 0.2, 0.5 (rate_at_zero.py)
# ---------------------------------------------------------------------------

EX, RUN = [0.0, 0.4, 0.9, 1.0], [0.2, 0.5]
yT = max(EX)
NE, NT = len(EX), EX.count(yT)

# The cut-off law at yT, found in double: the best rho
from scipy.optimize import minimize_scalar  # noqa: E402


def cut_off_L(r):
    return (NE * np.log(r) + sum(r * (y - yT) for y in EX)
            + sum(np.log1p(-np.exp(r * (s - yT))) for s in RUN))


rho_hat = float(minimize_scalar(lambda r: -cut_off_L(r), bounds=(0.1, 20),
                                method="bounded",
                                options={"xatol": 1e-14}).x)
t_hat = [float(np.exp(rho_hat * (s - yT)) / -np.expm1(rho_hat * (s - yT)))
         for s in RUN]

# (a) in 50 digits, with the same multipliers
lam50 = [mp.mpf(1)] * (NE - NT)
lamT = (sum(mp.mpf(t) for t in t_hat) - (NE - NT)) / NT
lam50 += [lamT] * NT
mu50 = [-mp.mpf(t) for t in t_hat]
B50 = (NE * mp.log(rho_hat) + sum(rho_hat * (mp.mpf(y) - yT) for y in EX)
       + sum(mp.log(1 - mp.exp(rho_hat * (mp.mpf(s) - yT))) for s in RUN))

# (b) certified. The floats are exact numbers; lambda_T and T exact.
F = Fraction
lamT_exact = (sum(F(t) for t in t_hat) - (NE - NT)) / NT
T_exact = (sum(F(y) for y in EX if y < yT) + NT * lamT_exact * F(yT)
           - sum(F(t) * F(s) for t, s in zip(t_hat, RUN)))


def ivq(q):
    """An interval holding the rational q."""
    return iv.mpf(q.numerator) / iv.mpf(q.denominator)


def g_star_iv(k, lam):
    """g_k*(lam) in intervals; lam = 1 exactly gives -lgG(1 + k) (0 log 0
    = 0), and lam an interval must lie below 1."""
    if lam is None:
        return -iv.loggamma(1 + k)
    a = k * (1 - lam)
    assert a.a > 0
    return a * (iv.log(a) - 1) - iv.loggamma(1 + k)


def log_S_upper_iv(k, u):
    """log of the elementary bound, as an interval (its upper end is used)."""
    G1 = iv.gamma(1 + k)
    first = iv.log(1 - iv.exp(u - iv.exp(u / k)) / G1)
    X = iv.exp(u / k)
    second = iv.log(k) + (k - 1) * u / k - X - iv.log(G1)
    return first, second


def s_star_iv(k, t, tol=1e-4):
    """An upper bound on sup_v log S_k(v) + t v (k <= 1): log S_k falls, so
    on a cell [va, vb] it is at most log S_k(va) + t vb, with S_k(va) at most
    its elementary bound. Below v_lo the value is at most t v_lo; above v_hi
    the second elementary bound's log + t v falls (its slope
    (k - 1)/k - X/k + t is negative there)."""
    v0 = float(np.log(t / (1 + t)))
    v_lo, v_hi = v0 - 4.0, max(0.0, float(k) * np.log(max(float(k) * (t + 1), 1e-300))) + 0.5
    # the slope of the second bound at v_hi must be negative
    kk = float(k)
    assert (kk - 1) / kk - np.exp(v_hi / kk) / kk + t < 0
    kiv, tiv = iv.mpf(k), iv.mpf(t)

    def at(va, vb):
        first, second = log_S_upper_iv(kiv, iv.mpf(va))
        up = second.b if first.b > second.b else first.b
        return (up + tiv * iv.mpf(vb)).b

    def value(v):
        # The guide, not a bound: the elementary bound's log + t v at a
        # point, which the cells' values come down to (the true value can be
        # lower by more than tol, and the cells would split without end)
        with mp.workdps(20):
            return float(min(mp.log(S_upper(mp.mpf(kk), mp.mpf(v))), 0)
                         + t * v)

    tail_hi = (log_S_upper_iv(kiv, iv.mpf(v_hi))[1] + tiv * iv.mpf(v_hi)).b
    tail_lo = (tiv * iv.mpf(v_lo)).b
    cells = list(np.linspace(v_lo, v_hi, 65))
    cells = list(zip(cells[:-1], cells[1:]))
    best_seen = max(value(v) for v in np.linspace(v_lo, v_hi, 65))
    for _ in range(60):
        ups = [at(a, b) for a, b in cells]
        top = max(ups)
        if float(top.b) - best_seen < tol:
            break
        cut = best_seen + tol / 2
        new = []
        for (a, b), u in zip(cells, ups):
            if u > cut:
                mid = (a + b) / 2
                new += [(a, mid), (mid, b)]
                best_seen = max(best_seen, value(mid))
            else:
                new.append((a, b))
        cells = new
    out = top
    for other in (tail_hi, tail_lo):
        out = other if other > out else out
    return out, len(cells)


Ne_iv = iv.mpf(NE)
B_low = (Ne_iv * iv.log(iv.mpf(rho_hat))
         + sum(iv.mpf(rho_hat) * (iv.mpf(y) - iv.mpf(yT)) for y in EX)
         + sum(iv.log(1 - iv.exp(iv.mpf(rho_hat) * (iv.mpf(s) - iv.mpf(yT))))
               for s in RUN)).a
negT = -ivq(T_exact)
const = Ne_iv * (iv.log(Ne_iv / negT) - 1)

profile = {0.2: -8.053e-01, 0.05: -3.904e-01, 0.01: -1.339e-01,
           0.002: -3.814e-02}
print("3. case 1, B =", mp.nstr(B50, 12), " rho =", mp.nstr(rho_hat, 10),
      " t =", [round(t, 6) for t in t_hat], " lambda_T =",
      mp.nstr(lamT, 8))
print("   k      bound - B (50 digits)  certified bound - B  profile - B"
      "  cells")
for k in (0.2, 0.05, 0.01, 0.002):
    kd = mp.mpf(k)
    b50 = D(kd, [mp.mpf(y) for y in EX], [1] * NE, [mp.mpf(s) for s in RUN],
            [1, 1], lam50, mu50) - B50
    kiv = iv.mpf(k)
    total = const
    for y in EX:
        lam = None if y < yT else ivq(lamT_exact)  # (None: exactly 1)
        total += g_star_iv(kiv, lam)
    used = 0
    for t in t_hat:
        up, c = s_star_iv(k, t)
        total += up
        used += c
    print(f"   {k:<6} {float(b50):>20.6f} {float((total - B_low).b):>20.6f} "
          f"{profile[k]:>12.4f}  {used}")
    assert (total - B_low).b < 0
