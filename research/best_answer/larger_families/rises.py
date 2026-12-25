"""Whether L rises from a limit law that the data are best at: the signs of
the written argument, from the rows alone."""
import numpy as np

from concave import LogGamma, best, mirror, split

SAME = 1e-5


def from_cut_above(rows, law):
    """GeneralizedGamma near the best power law cut off above m. True: some
    member beats it. False: L falls from it."""
    _, m, r = law
    s, e, n = (np.asarray(v, float) for v in rows)
    if np.any(np.abs(e - m) < SAME):  # a failure at m, or an end there
        return False
    F = lambda y: np.exp(np.minimum(r * (y - m), 0.0))
    marks = np.r_[s[np.isfinite(s)], e[np.isfinite(e)]]
    y = marks[marks < m].max()
    if np.any((s == y) & (e == y)):
        return False
    start = (s == y) & (e != y)
    end = (e == y) & (s != y)
    D = F(e) - np.where(np.isneginf(s), 0.0, F(np.where(np.isneginf(s), 0, s)))
    return bool((n[start] * F(y) / D[start]).sum() > (n[end] * F(y) / D[end]).sum())


def from_cut_below(rows, law):
    L, m, r = law
    return from_cut_above(mirror(rows), (L, -m, r))


def from_two_tails(rows, law):
    """GeneralizedF near the best law with two exponential tails."""
    _, m, a, b = law
    s, e, n = (np.asarray(v, float) for v in rows)
    if np.any((np.abs(s - m) < SAME) & (s == e)):
        return False
    if max(a, b) > 1e6 * min(a, b):
        return None
    p, q = b / (a + b), a / (a + b)
    F = lambda y: p * np.exp(a * (y - m))
    S = lambda y: q * np.exp(-b * (y - m))
    t = 0.0  # 0 too where the law is as good as any law can be
    for si, ei, ni in zip(s, e, n):
        if ei <= m or si >= m:
            t += ni
        else:
            f, g = (F(si) if si > -np.inf else 0.0), (S(ei) if ei < np.inf else 0.0)
            t -= ni * (f + g) / (1 - f - g)
    return bool(t > 1e-6 * n.sum())


def f_from_gamma(rows, member):
    """The slope of L into the GeneralizedF at the best GeneralizedGamma:
    the rows' mean of (G - k)^2 - k, for G = e^z the unit's Gamma value."""
    _, sign, k, beta, c = member
    R = rows if sign > 0 else mirror(rows)
    law = LogGamma([k])
    t = 0.0
    for s, e, n in zip(*(np.asarray(v, float) for v in R)):
        # the integral of ((x - k)^2 - k) x^(k-1) e^-x is -(x - k - 1) x^k e^-x ...
        if s == e:
            x = np.exp(beta * s - c)
            t += n * ((x - k) ** 2 - k)
        else:
            z = np.array([[beta * v - c if np.isfinite(v) else (-1e6 if v < 0 else 700.0) for v in (s, e)]])
            # d/dx [-(x - k + 1) x^k e^-x] = (x^2 - 2 k x + k^2 - k) x^(k-1) e^-x
            U = [0.0 if not np.isfinite(v) else -(np.exp(w) - k + 1) * np.exp(law.logf(np.array([[w]]))[0, 0]) for v, w in zip((s, e), z[0])]
            F, S = law.logF(z)[0], law.logS(z)[0]
            f0, f1 = (0.0 if s == -np.inf else np.exp(F[0])), (1.0 if e == np.inf else np.exp(F[1]))
            s0, s1 = (1.0 if s == -np.inf else np.exp(S[0])), (0.0 if e == np.inf else np.exp(S[1]))
            D = f1 - f0 if f0 < 0.5 else s0 - s1
            t += n * (U[1] - U[0]) / D
    return float(t)
