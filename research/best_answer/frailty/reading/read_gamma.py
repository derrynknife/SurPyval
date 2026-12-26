"""Reader's trial of the shared gamma frailty proofs: own likelihood, own search from many starts,
fits moved off the top. Seeds fixed: SEED argument, samples 0..COUNT-1."""

import sys, warnings, numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln
import surpyval as sp
from surpyval.univariate.regression.frailty import _variance_proof as V
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter

warnings.simplefilter("ignore")
np.seterr(all="ignore")
print(V.__file__)


def ll(name, p, t, x, d, n, Z, g):  # p: (log b,) level, beta ; t = theta
    b = 1.0 if name == "Exponential" else np.exp(p[0])
    q = p if name == "Exponential" else p[1:]
    eta = q[0] + Z @ q[1:]
    lx = np.log(x)
    h = np.log(b) + (b - 1) * lx + eta
    H = n * np.exp(b * lx + eta)
    G = g.max() + 1
    D = np.bincount(g, n * d, G)
    HH = np.bincount(g, H, G)
    ev = float((n * d) @ h)
    if t < 1e-13:
        return ev - HH.sum()
    out = 0.0
    for Dg, Hg in zip(D, HH):
        out += np.sum(np.log1p(t * np.arange(int(Dg)))) - (
            Dg + 1 / t
        ) * np.log1p(t * Hg)
    return ev + out


def best(name, x, d, n, Z, g, rng, extra):
    k = (name != "Exponential") + 1 + Z.shape[1]
    sup = -np.inf
    f = lambda q: -np.nan_to_num(
        ll(name, q[:-1], np.exp(q[-1]) if q[-1] > -25 else 0.0, x, d, n, Z, g),
        nan=-1e9,
        neginf=-1e9,
        posinf=-1e9,
    )
    starts = [
        np.r_[rng.normal(size=k) * 0.5, rng.uniform(-6, 3)] for _ in range(5)
    ] + [extra]
    for s in starts:
        s = np.array(s, float)
        for _ in range(2):
            r = minimize(
                f,
                s,
                method="Nelder-Mead",
                options=dict(xatol=1e-9, fatol=1e-12, maxiter=3000),
            )
            s = r.x
        sup = max(sup, -r.fun)
        f0 = lambda q: -np.nan_to_num(
            ll(name, q, 0.0, x, d, n, Z, g), nan=-1e9, neginf=-1e9
        )
    r = minimize(
        f0,
        s[:-1],
        method="Nelder-Mead",
        options=dict(xatol=1e-9, fatol=1e-12, maxiter=3000),
    )
    return max(sup, -r.fun)


seed, count = int(sys.argv[1]), int(sys.argv[2])
tally = dict(
    fits=0, verified=0, wrong=0, moved=0, moved_wrong=0, small_gap=0, refused=0
)
for i in range(count):
    rng = np.random.default_rng([seed, i])
    name = ["Weibull", "Exponential"][i % 2]
    G = int(rng.integers(2, 6))
    m = int(rng.integers(1, 5))
    g = np.repeat(np.arange(G), m)
    w = rng.gamma(1 / 0.8, 0.8, G) if rng.random() < 0.5 else np.ones(G)
    x = (
        np.round((rng.exponential(size=g.size) / w[g]) ** (1 / 1.5) * 10, 1)
        + 0.1
    )
    stop = rng.uniform(5, 25, g.size)
    d = (x <= stop) * 1
    x = np.minimum(x, stop)
    n = (
        rng.integers(1, 3, g.size)
        if rng.random() < 0.3
        else np.ones(g.size, int)
    )
    p = int(rng.integers(0, 2))
    Z = rng.normal(size=(g.size, p))
    if d.sum() < 3:
        continue
    F = getattr(sp, name + "Frailty")
    kw = dict(Z=Z) if p else dict(Z=None)
    try:
        mod = (
            F.fit(
                x, Z=Z if p else np.zeros((g.size, 0)), groups=g, c=1 - d, n=n
            )
            if p
            else F.fit(x, groups=g, c=1 - d, n=n)
        )
    except Exception as e:
        tally["refused"] += 1
        if i < 30:
            print(i, type(e).__name__, str(e)[:90])
        continue
    tally["fits"] += 1
    if mod.maximum != "verified":
        continue
    tally["verified"] += 1
    dp = np.asarray(mod.dist_params, float)
    beta = np.asarray(mod.beta, float).ravel()[:p]
    th = float(mod.theta)
    q = (
        np.r_[np.log(dp[1]), -dp[1] * np.log(dp[0]), beta]
        if name == "Weibull"
        else np.r_[np.log(dp[0]), beta]
    )
    here = ll(name, q, th, x, d, n, Z, g)
    sup = best(name, x, d, n, Z, g, rng, np.r_[q, np.log(max(th, 1e-3))])
    if sup > here + mod.maximum_gap + 1e-9 * (1 + abs(here)):
        tally["wrong" if sup > here + 1e-6 else "small_gap"] += 1
        print("VERIFIED", i, name, th, sup - here, mod.maximum_gap)
    if abs(here + mod._neg_ll) > 1e-7:
        print("ll differs", i, here, mod._neg_ll)
    for size in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0):
        dp2 = dp * np.exp(size * rng.normal(size=dp.size))
        b2 = beta + size * rng.normal(size=p)
        t2 = (
            max(th * np.exp(size * rng.normal()), 0)
            if th > 1e-9
            else (size * 0.1 if rng.random() < 0.5 else 0.0)
        )
        q2 = (
            np.r_[np.log(dp2[1]), -dp2[1] * np.log(dp2[0]), b2]
            if name == "Weibull"
            else np.r_[np.log(dp2[0]), b2]
        )
        l2 = ll(name, q2, t2, x, d, n, Z, g)
        c = V.prove_gamma(
            x.astype(float),
            np.where(d == 1, 0, -1),
            n.astype(float),
            Z,
            g,
            [V.Cause(name, dp2, b2, np.arange(p))],
            t2,
            -l2,
        )
        tally["moved"] += 1
        if c.gap is not None:
            short = max(sup, here) - l2
            if short > c.gap + 1e-9 * (1 + abs(l2)):
                tally["moved_wrong" if short > 1e-6 else "small_gap"] += 1
                print(
                    "MOVED",
                    i,
                    name,
                    size,
                    "short",
                    short,
                    "gap",
                    c.gap,
                    "theta",
                    t2,
                )
print(tally)
