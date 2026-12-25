"""Gamma, Beta, InverseGaussian and ExpoWeibull: B from the data, the best
member by a search, and the family's own tests (README, section 8).

Rows are ranges of the age (Beta: of x in (0, 1)), as (s, e, n), with s = 0
for a unit found failed and e = inf for one still running.
"""
import numpy as np
from scipy import special as sp
from scipy.optimize import minimize, minimize_scalar

from limits import cut_above

np.seterr(all="ignore")


def _L(R, logF, logS, logf):
    """L from a law's log F, log S and log density (functions of the age)."""
    s, e, n = R
    x = s == e
    out = (n[x] * logf(s[x])).sum()
    o = ~x
    lo = np.where(s[o] > 0, s[o], np.nan)
    hi = np.where(np.isfinite(e[o]), e[o], np.nan)
    with np.errstate(all="ignore"):
        F0 = np.where(np.isnan(lo), -np.inf, logF(np.nan_to_num(lo, nan=1.0)))
        S0 = np.where(np.isnan(lo), 0.0, logS(np.nan_to_num(lo, nan=1.0)))
        F1 = np.where(np.isnan(hi), 0.0, logF(np.nan_to_num(hi, nan=1.0)))
        S1 = np.where(np.isnan(hi), -np.inf, logS(np.nan_to_num(hi, nan=1.0)))
        # the chance of the range on whichever side keeps its digits
        a = F1 + np.log(-np.expm1(np.minimum(F0 - F1, -1e-300)))
        b = S0 + np.log(-np.expm1(np.minimum(S1 - S0, -1e-300)))
        D = np.where(F0 < S0, a, b)
    v = out + (n[o] * D).sum()
    return float(v) if np.isfinite(v) else -np.inf


# -- the families, each by its parameters on a log scale ---------------------


def gamma(p, R):
    a, r = np.exp(p)  # shape, rate

    def logF(x):  # by its series where r x is next to nothing
        lt = p[1] + np.log(x)
        small = a * lt - sp.gammaln(a + 1) + np.log1p(-a * np.exp(lt) / (a + 1))
        return np.where(lt < -30, small, np.log(sp.gammainc(a, np.exp(lt))))

    def logS(x):
        lt = p[1] + np.log(x)
        F = logF(x)
        return np.where(lt < -30, np.log(-np.expm1(np.minimum(F, -1e-300))), np.log(sp.gammaincc(a, np.exp(lt))))

    return _L(
        R,
        logF,
        logS,
        lambda x: a * p[1] + (a - 1) * np.log(x) - r * x - sp.gammaln(a),
    )


def beta(p, R):
    a, b = np.exp(p)
    return _L(
        R,
        lambda x: np.log(sp.betainc(a, b, x)),
        lambda x: np.log(sp.betainc(b, a, 1 - x)),
        lambda x: (a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - sp.betaln(a, b),
    )


def _ig_logF(x, mu, lam):
    u = np.sqrt(lam / x)
    a = sp.log_ndtr(u * (x / mu - 1))
    b = 2 * lam / mu + sp.log_ndtr(-u * (x / mu + 1))
    return np.logaddexp(a, b)


def _ig_logS(x, mu, lam):
    u = np.sqrt(lam / x)
    a = sp.log_ndtr(-u * (x / mu - 1))
    b = 2 * lam / mu + sp.log_ndtr(-u * (x / mu + 1))
    return a + np.log(-np.expm1(np.minimum(b - a, -1e-300)))


def inverse_gaussian(p, R):
    mu, lam = np.exp(p)
    return _L(
        R,
        lambda x: _ig_logF(x, mu, lam),
        lambda x: _ig_logS(x, mu, lam),
        lambda x: 0.5 * np.log(lam / (2 * np.pi * x**3)) - lam * (x - mu) ** 2 / (2 * mu**2 * x),
    )


def levy(lam, R):
    """InverseGaussian with an infinite mean: F(x) = 2 Phi(-sqrt(lam / x))."""
    return _L(
        R,
        lambda x: np.log(2) + sp.log_ndtr(-np.sqrt(lam / x)),
        lambda x: np.log(sp.erf(np.sqrt(lam / (2 * x)))),
        lambda x: 0.5 * np.log(lam / (2 * np.pi * x**3)) - lam / (2 * x),
    )


def expo_weibull(p, R):
    """F = (1 - exp(-(x/alpha)^beta))^mu, by log alpha, log beta, log mu."""
    la, lb, lm = p
    b, m = np.exp(lb), np.exp(lm)
    z = lambda x: b * (np.log(x) - la)
    def lG(x):  # log(1 - exp(-e^z)), with its digits for a large mu either side
        t = z(x)
        w = np.exp(t)
        mid = np.where(w < 0.69, np.log(-np.expm1(-w)), np.log1p(-np.exp(-w)))
        return np.where(t < -30, t - w / 2, mid)  # e^z far below 1: log w
    return _L(
        R,
        lambda x: m * lG(x),
        lambda x: np.log(-np.expm1(np.minimum(m * lG(x), -1e-300))),
        lambda x: lm + lb - np.log(x) + (m - 1) * lG(x) + z(x) - np.exp(z(x)),
    )


def frechet(p, R):
    """F = exp(-(x/s)^-a), by log s, log a."""
    ls, a = p[0], np.exp(p[1])
    t = lambda x: -a * (np.log(x) - ls)
    return _L(
        R,
        lambda x: -np.exp(t(x)),
        lambda x: np.log(-np.expm1(-np.exp(t(x)))),
        lambda x: np.log(a) - np.log(x) + t(x) - np.exp(t(x)),
    )


# -- B and the best member ----------------------------------------------------


def flat(R):
    s, e, n = R
    if np.any(s == e) or np.any((s > 0) & np.isfinite(e)):
        return -np.inf
    f, g = n[s == 0].sum(), n[np.isinf(e)].sum()
    return float(f * np.log(f / (f + g)) + g * np.log(g / (f + g)))


def _climb(f, starts, R, iters=600):
    top, at = -np.inf, None
    g = lambda p: -v if np.isfinite(v := f(p, R)) else 1e300
    for p0 in starts:
        r = minimize(g, p0, method="Nelder-Mead", options=dict(maxiter=iters, xatol=1e-9, fatol=1e-12, adaptive=True))
        r = minimize(g, r.x, method="Nelder-Mead", options=dict(maxiter=iters, xatol=1e-10, fatol=1e-13, adaptive=True))
        if -r.fun > top:
            top, at = -r.fun, r.x
    return top, at


def _ages(R):
    s, e = R[0], R[1]
    v = np.r_[s[s > 0], e[np.isfinite(e)]]
    return v


def limits_of(family, R):
    """B: the best limit law that isn't a member (and the flat law)."""
    # The InverseGaussian can't flatten: its slope on the log age is
    # -1/2 - p e^y + q e^-y, which changes at a rate of at least 1/2 wherever
    # it is near 0. So the flat law isn't one of its limits.
    out = {} if family == "inverse_gaussian" else {"flat": flat(R)}
    v = _ages(R)
    if family == "inverse_gaussian":
        r = minimize_scalar(lambda t: -levy(np.exp(t), R), bounds=(np.log(v.min()) - 12, np.log(v.max()) + 12), method="bounded", options=dict(xatol=1e-12))
        g = np.linspace(np.log(v.min()) - 12, np.log(v.max()) + 12, 400)
        i = np.argmax([levy(np.exp(t), R) for t in g])
        r2 = minimize_scalar(lambda t: -levy(np.exp(t), R), bounds=(g[max(i - 1, 0)], g[min(i + 1, 399)]), method="bounded", options=dict(xatol=1e-13))
        out["Levy"] = max(-r.fun, -r2.fun)
    if family == "expo_weibull":
        ly = np.log(v)
        starts = [(np.median(ly) + d, np.log(a)) for d in (-1, 0, 1) for a in (0.5, 2, 8)]
        out["Frechet"] = _climb(frechet, starts, R)[0]
        y = (np.where(R[0] > 0, np.log(np.where(R[0] > 0, R[0], 1)), -np.inf), np.log(R[1]), R[2])
        L = cut_above(y)[0]
        out["cut off"] = L - float(np.sum(R[2][R[0] == R[1]] * np.log(R[0][R[0] == R[1]])))
    return max(out.values()), out


def member(family, R):
    v = _ages(R)
    m = np.log(np.median(v))
    if family == "gamma":
        f, starts = gamma, [(np.log(a), np.log(a) - m) for a in (0.1, 0.5, 2, 8, 40)]
    elif family == "beta":
        f, starts = beta, [(np.log(a), np.log(b)) for a in (0.2, 1, 5) for b in (0.2, 1, 5)]
    elif family == "inverse_gaussian":
        f, starts = inverse_gaussian, [(m + d, m + np.log(l)) for d in (0, 1, 3) for l in (0.3, 3, 30)]
    else:
        f = expo_weibull
        starts = [(m + d, np.log(b), np.log(u)) for d in (0, 1) for b in (0.7, 3) for u in (0.2, 1, 5)]
    return _climb(f, starts, R)


# -- the families' own tests ---------------------------------------------------


def test1(R, logit=False):
    s, e = R[0].copy(), R[1].copy()
    return s.max() > e.min() * (1 + 1e-12)


def test2(R, logit=False):
    s, e, n = R
    t = (lambda x: np.log(x / (1 - x))) if logit else np.log
    left, right = s == 0, np.isinf(e) & (s > 0)
    if (s == e).any() or ((s > 0) & np.isfinite(e)).any():
        return None
    return np.average(t(e[left]), weights=n[left]) > np.average(t(s[right]), weights=n[right]) + 1e-12


def ig_rise(R):
    """(b): failures outnumber the running units' F/(1 - F) at the best Levy law."""
    v = _ages(R)
    g = np.linspace(np.log(v.min()) - 12, np.log(v.max()) + 12, 400)
    i = np.argmax([levy(np.exp(t), R) for t in g])
    r = minimize_scalar(lambda t: -levy(np.exp(t), R), bounds=(g[max(i - 1, 0)], g[min(i + 1, 399)]), method="bounded", options=dict(xatol=1e-13))
    lam = np.exp(r.x)
    s, e, n = R
    run = np.isinf(e)
    F = 2 * sp.ndtr(-np.sqrt(lam / s[run]))
    return float(n[~run].sum() - (n[run] * F / (1 - F)).sum())


def exact(family, p, R):
    """L at one point in 50 digits: near a limit the doubles lose L."""
    import mpmath as mp

    mp.mp.dps = 50
    p = [mp.mpf(float(v)) for v in p]
    if family == "gamma":
        a, r = mp.exp(p[0]), mp.exp(p[1])
        F = lambda x: mp.gammainc(a, 0, r * x, regularized=True)
        lf = lambda x: a * mp.log(r) + (a - 1) * mp.log(x) - r * x - mp.loggamma(a)
    elif family == "beta":
        a, b = mp.exp(p[0]), mp.exp(p[1])
        F = lambda x: mp.betainc(a, b, 0, x, regularized=True)
        lf = lambda x: (a - 1) * mp.log(x) + (b - 1) * mp.log(1 - x) - mp.log(mp.beta(a, b))
    elif family == "inverse_gaussian":
        mu, lam = mp.exp(p[0]), mp.exp(p[1])
        F = lambda x: mp.ncdf(mp.sqrt(lam / x) * (x / mu - 1)) + mp.exp(2 * lam / mu) * mp.ncdf(-mp.sqrt(lam / x) * (x / mu + 1))
        lf = lambda x: mp.log(lam / (2 * mp.pi * x**3)) / 2 - lam * (x - mu) ** 2 / (2 * mu**2 * x)
    else:
        la, b, m = p[0], mp.exp(p[1]), mp.exp(p[2])
        z = lambda x: b * (mp.log(x) - la)
        # log G; where e^z is past 1e6, G is 1 to far more digits than any mu
        # log(1 - exp(-w)), w = e^z: expm1 keeps the digits of a small w,
        # log1p those of a large one (where mu can be large too)
        def lG(x):
            t = z(x)
            if t > 50:  # exp(-e^z) below e^-5e21: no mu from doubles can lift it
                return mp.mpf(0)
            w = mp.exp(t)
            return mp.log(-mp.expm1(-w)) if w < 1 else mp.log1p(-mp.exp(-w))
        F = lambda x: mp.exp(m * lG(x))
        lf = lambda x: mp.log(m * b / x) + (m - 1) * lG(x) + z(x) - mp.exp(z(x))
    t = mp.mpf(0)
    for s, e, n in zip(*(v.tolist() for v in R)):
        if s == e:
            t += n * lf(mp.mpf(s))
        else:
            hi = mp.mpf(1) if e == np.inf else F(mp.mpf(e))
            lo = mp.mpf(0) if s <= 0 else F(mp.mpf(s))
            t += n * mp.log(hi - lo)
    return float(t)
