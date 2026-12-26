"""Reader's trial of the lognormal and inverse Gaussian proofs: own quadrature, own search."""

import sys, warnings, numpy as np
from scipy.optimize import minimize
from surpyval.univariate.regression.frailty import (
    _variance_proof as V,
    _other_variance_proof as O,
)
import surpyval as sp

warnings.simplefilter("ignore")
np.seterr(all="ignore")


def logI(fam, D, H, t):  # own: Simpson over v, 4001 nodes about the peak
    if t < 1e-12:
        return -H if D >= 0 else 0
    nu = 1 / t
    lp = (
        (lambda v: 0.5 * np.log(nu / 2 / np.pi) - 0.5 * nu * v * v)
        if fam == "lognormal"
        else (
            lambda v: 0.5 * np.log(nu / 2 / np.pi)
            - v / 2
            - 2 * nu * np.sinh(v / 2) ** 2
        )
    )
    f = lambda v: D * v - H * np.exp(v) + lp(v)
    lo, hi = -60.0, 60.0
    for _ in range(4):
        v = np.linspace(lo, hi, 2001)
        y = f(v)
        k = np.argmax(y)
        on = np.flatnonzero(y > y[k] - 45)
        lo, hi = v[max(on[0] - 1, 0)], v[min(on[-1] + 1, 2000)]
    v = np.linspace(lo, hi, 4001)
    y = f(v)
    m = y.max()
    w = np.ones(4001)
    w[1:-1:2] = 4
    w[2:-1:2] = 2
    return m + np.log(w @ np.exp(y - m) * (v[1] - v[0]) / 3)


def ll(fam, name, p, t, x, d, n, Z, g):
    b = 1.0 if name == "Exponential" else np.exp(p[0])
    q = p if name == "Exponential" else p[1:]
    eta = q[0] + Z @ q[1:]
    lx = np.log(x)
    h = np.log(b) + (b - 1) * lx + eta
    H = n * np.exp(b * lx + eta)
    G = g.max() + 1
    D = np.bincount(g, n * d, G)
    HH = np.bincount(g, H, G)
    if not np.isfinite(HH).all():
        return -np.inf
    return float((n * d) @ h) + sum(logI(fam, a, c, t) for a, c in zip(D, HH))


seed, count = int(sys.argv[1]), int(sys.argv[2])
T = dict(
    fits=0,
    proven=0,
    wrong=0,
    moved=0,
    moved_proven=0,
    moved_wrong=0,
    small_gap=0,
    better=0,
    better_wrong=0,
    refused=0,
)
why = {}
for i in range(count):
    rng = np.random.default_rng([seed, i])
    fam = ["lognormal", "inverse_gaussian"][i % 2]
    name = ["Weibull", "Exponential"][(i // 2) % 2]
    G = int(rng.integers(2, 6))
    m = int(rng.integers(2, 5))
    g = np.repeat(np.arange(G), m)
    w = np.exp(rng.normal(size=G) * rng.choice([0, 0.7, 1.5]))
    x = (
        np.round((rng.exponential(size=g.size) / w[g]) ** (1 / 1.5) * 10, 1)
        + 0.1
    )
    stop = rng.uniform(5, 25, g.size)
    d = (x <= stop) * 1
    x = np.minimum(x, stop)
    n = np.ones(g.size, int)
    Z = np.zeros((g.size, 0))
    if d.sum() < 3:
        continue
    try:
        mod = (
            getattr(sp, name + "Frailty").fit(x, groups=g, c=1 - d, family=fam)
            if False
            else sp.univariate.regression.frailty.frailty_fitter.FrailtyFitter.create(
                getattr(sp, name), fam
            ).fit(
                x, groups=g, c=1 - d
            )
        )
    except Exception as e:
        T["refused"] += 1
        print(i, type(e).__name__, str(e)[:80])
        continue
    T["fits"] += 1
    dp = np.asarray(mod.dist_params, float)
    th = float(mod.theta)
    to = lambda dp: (
        np.r_[np.log(dp[1]), -dp[1] * np.log(dp[0])]
        if name == "Weibull"
        else np.r_[np.log(dp[0])]
    )
    f = lambda q: -np.nan_to_num(
        ll(
            fam,
            name,
            q[:-1],
            np.exp(q[-1]) if q[-1] > -25 else 0.0,
            x,
            d,
            n,
            Z,
            g,
        ),
        nan=-1e9,
        neginf=-1e9,
        posinf=-1e9,
    )
    sup = -np.inf
    for s in [
        np.r_[to(dp), np.log(max(th, 1e-2))],
        np.r_[to(dp), 0.0],
        np.r_[to(dp), 2.0],
    ]:
        r = minimize(
            f,
            s,
            method="Nelder-Mead",
            options=dict(xatol=1e-7, fatol=1e-10, maxiter=500),
        )
        sup = max(sup, -r.fun)
    f0 = lambda q: f(np.r_[q, -30.0])
    r = minimize(
        f0, to(dp), method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-11)
    )
    sup = max(sup, -r.fun)
    for size in (0, 1e-5, 1e-3, 1e-1):
        dp2 = dp * np.exp(size * rng.normal(size=dp.size))
        t2 = (
            th * np.exp(size * rng.normal())
            if th > 1e-9
            else size * 0.1 * (rng.random() < 0.5)
        )
        l = ll(fam, name, to(dp2), t2, x, d, n, Z, g)
        c = O.prove_other(
            x.astype(float),
            d == 1,
            n.astype(float),
            Z,
            g,
            V.Cause(name, dp2, np.zeros(0), np.arange(0)),
            fam,
            t2,
            -l,
        )
        T["moved"] += 1
        short = sup - l
        if c.gap is not None:
            T["moved_proven"] += 1
            if short > c.gap + 2e-9 * (1 + abs(l)):
                T["moved_wrong" if short > 1e-6 else "small_gap"] += 1
                print(
                    "PROVEN",
                    i,
                    fam,
                    name,
                    size,
                    "short",
                    short,
                    "gap",
                    c.gap,
                    "theta",
                    t2,
                )
        elif c.better:
            T["better"] += 1
            t3, pb, by = c.better
            got = ll(fam, name, to(pb[0][0]), min(t3, 1e8), x, d, n, Z, g) - l
            if abs(got - by) > 1e-6 * (1 + by):
                T["better_wrong"] += 1
                print("BETTER", i, fam, t3, by, got)
        else:
            why[c.reason] = why.get(c.reason, 0) + 1
print(T, why)
