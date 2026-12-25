"""The likelihoods, and a search from many starts, written apart from the
package: what every claim in notes.md is tested against.

A sample is a dict: x (the age; for an interval its upper end), lo (its lower
end), kind ('o' failed at x, 'r' running at x, 'l' failed by x, 'i' failed in
(lo, x]), tl (entered at, 0 for from new), Zs and Zl (the covariates of the
share and of the life, without the constant), n (how many units).
Parameters: share constant, share coefficients, life constant, life
coefficients, log shape. The life is log(scale), so a coefficient above 0 is a
longer life."""

import numpy as np
from scipy import optimize, special

LAWS = ("Exponential", "Weibull", "LogNormal", "LogLogistic", "Gamma")
MODELS = ("mix", "ptc", "zi")


def law_logs(law, y, m, s):
    """log density of the age (without its Jacobian -y), log F, log S at the
    log age y, with log scale m and shape s (b = s; 1 for Exponential)."""
    z = s * (y - m)
    with np.errstate(all="ignore"):
        if law in ("Exponential", "Weibull"):
            H = np.exp(z)
            # (log(1 - exp(-H)) is z where H is next to 0, or underflows: the
            # first run of check_package.py lost it, and with it a survival)
            lF = np.where(z < -30, z, np.log(-np.expm1(-H)))
            return np.log(s) + z - H, lF, -H
        if law == "LogLogistic":
            return (np.log(s) + z - 2 * np.logaddexp(0, z),
                    -np.logaddexp(0, -z), -np.logaddexp(0, z))
        if law == "LogNormal":
            return (np.log(s) - 0.5 * z * z - 0.5 * np.log(2 * np.pi),
                    special.log_ndtr(z), special.log_ndtr(-z))
        # Gamma: shape s, scale exp(m)
        u = np.exp(y - m)
        lf = s * (y - m) - u - special.gammaln(s)
        F, S = special.gammainc(s, u), special.gammaincc(s, u)
        small = F < 1e-290
        lF = np.where(small, s * (y - m) - u - special.gammaln(s + 1)
                      + np.log1p(u / (s + 1)), np.log(np.where(small, 1, F)))
        lS = np.where(S < 1e-290, (s - 1) * (y - m) - u - special.gammaln(s),
                      np.log(np.where(S < 1e-290, 1, S)))
        return lf, lF, lS


def split(d, p):
    ks, kl = d["Zs"].shape[1], d["Zl"].shape[1]
    a = p[0] + d["Zs"] @ p[1:1 + ks]
    m = p[1 + ks] + d["Zl"] @ p[2 + ks:2 + ks + kl]
    s = 1.0 if d["law"] == "Exponential" else np.exp(np.clip(p[-1], -700, 700))
    return a, m, s


def size(d):
    return 2 + d["Zs"].shape[1] + d["Zl"].shape[1] + (
        d["law"] != "Exponential")


def log_pop(d, a, m, s, x):
    """log of the population's S and F at the ages x (0 for from new)."""
    with np.errstate(all="ignore"):
        at0 = x <= 0
        y = np.log(np.where(at0, 1.0, x))
        lf, lF, lS = law_logs(d["law"], y, m, s)
        lF, lS = np.where(at0, -np.inf, lF), np.where(at0, 0.0, lS)
        lp, lq = -np.logaddexp(0, -a), -np.logaddexp(0, a)
        if d["model"] == "mix":
            return np.logaddexp(lq, lp + lS), lp + lF, lp + lf - y
        if d["model"] == "zi":
            return lq + lS, np.logaddexp(lp, lq + lF), lq + lf - y
        H = np.exp(a + lF)
        return -H, np.log(-np.expm1(-H)), a + lf - y - H


def loglik(d, p):
    a, m, s = split(d, np.asarray(p, float))
    x, k = d["x"], d["kind"]
    lS, lF, lf = log_pop(d, a, m, s, x)
    out = np.where(k == "o", lf, np.where(k == "r", lS, lF))
    if d["model"] == "zi":
        out = np.where((k == "o") & (x == 0), -np.logaddexp(0, -a), out)
    i = k == "i"
    with np.errstate(all="ignore"):
        if i.any():
            lo, _, _ = log_pop(d, a, m, s, d["lo"])
            out = np.where(i, lo + np.log(-np.expm1(lS - lo)), out)
        late = d["tl"] > 0
        if late.any():
            lt, _, _ = log_pop(d, a, m, s, d["tl"])
            both = late & (k == "l")
            out = np.where(both, lt + np.log(-np.expm1(lS - lt)), out)
            out = np.where(late, out - lt, out)
    v = float(np.sum(d["n"] * out))
    return v if np.isfinite(v) else -np.inf


def starts(d, rng, count):
    ks, kl = d["Zs"].shape[1], d["Zl"].shape[1]
    y = np.log(d["x"][d["x"] > 0])
    for _ in range(count):
        p = np.zeros(size(d))
        p[0] = rng.normal() * 2
        p[1:1 + ks] = rng.normal(size=ks) * 1.5
        p[1 + ks] = rng.uniform(y.min(), y.max() + 1)
        p[2 + ks:2 + ks + kl] = rng.normal(size=kl)
        if d["law"] != "Exponential":
            p[-1] = rng.normal() * 0.8
        yield p


def search(d, seed=0, count=24, extra=()):
    """The highest log-likelihood found, where, and every stop."""
    rng = np.random.default_rng(seed)
    stops = []

    def f(p):
        v = loglik(d, p)
        return -v if np.isfinite(v) else 1e10

    for p in [*extra, *starts(d, rng, count)]:
        if f(p) >= 1e10:
            continue
        r = optimize.minimize(f, p, method="BFGS",
                              options=dict(maxiter=400, gtol=1e-7))
        r = optimize.minimize(f, r.x, method="Nelder-Mead", options=dict(
            maxiter=200 * len(p), xatol=1e-9, fatol=1e-12, adaptive=True))
        stops.append((-r.fun, r.x))
    stops.sort(key=lambda s: -s[0])
    return stops


def sample(rng, model, law, n, groups=2, on_life=True, continuous=False,
           follow=None, left=0.0, late=0.0, zeros=0.2):
    """A random sample with covariates that name groups (or one continuous)."""
    g = rng.integers(0, groups, n)
    Z = np.column_stack([(g == j).astype(float) for j in range(1, groups)])
    if continuous:
        Z = np.round(rng.normal(size=(n, 1)), 2)
    w = np.exp(rng.normal() * 0.5) * rng.weibull(np.exp(rng.normal() * .5), n)
    w = w * np.exp(rng.normal() * Z[:, 0])
    follow = np.exp(rng.normal() * 0.8) if follow is None else follow
    end = follow * np.where(rng.random(n) < .5, 1, rng.uniform(.3, 1, n))
    never = (model != "zi") & (rng.random(n) < rng.uniform(0, .7))
    x = np.where(never, end, np.minimum(w, end))
    kind = np.where(never | (w > end), "r", "o")
    if model == "zi":
        z = rng.random(n) < zeros
        x, kind = np.where(z, 0.0, x), np.where(z, "o", kind)
    x = np.where(x > 0, np.maximum(np.round(x, 3), 1e-3), 0.0)
    lf = (kind == "o") & (rng.random(n) < left)
    kind = np.where(lf, "l", kind)
    x = np.where(lf, np.round(x * 1.3 + .01, 3), x)
    tl = np.where((rng.random(n) < late) & (x > 0), np.round(x * .5, 3), 0.0)
    return dict(model=model, law=law, x=x, kind=kind.astype("U1"), tl=tl,
                lo=np.zeros(n), Zs=Z, Zl=Z if on_life else Z[:, :0],
                n=np.ones(n), g=g)
