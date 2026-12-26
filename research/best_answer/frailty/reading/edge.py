import numpy as np, warnings, surpyval as sp
from surpyval.univariate.regression.frailty import _variance_proof as V
from surpyval.univariate.competing_risks import CompetingRisksFrailty

warnings.simplefilter("ignore")
np.seterr(all="ignore")
src = (
    open("read_gamma.py")
    .read()
    .split("seed,count=")[0]
    .replace("print(V.__file__)", "")
)
exec(src)
bad = pr = 0
for i in range(12):  # near-collinear covariates: moved fits
    rng = np.random.default_rng([5, i])
    G = 6
    g = np.repeat(np.arange(G), 4)
    z = rng.normal(size=24)
    Z = np.column_stack(
        [z, z * (1 + 10.0 ** rng.integers(-9, -3) * rng.normal(size=24))]
    )
    x = rng.exponential(size=24) * 10
    d = (rng.random(24) < 0.8) * 1
    n = np.ones(24, int)
    try:
        m = sp.WeibullFrailty.fit(x, Z=Z, groups=g, c=1 - d)
    except Exception as e:
        print(i, type(e).__name__)
        continue
    b = np.nan_to_num(np.asarray(m.beta, float))
    dp = np.asarray(m.dist_params, float)
    th = float(m.theta)
    q = np.r_[np.log(dp[1]), -dp[1] * np.log(dp[0]), b]
    here = ll("Weibull", q, th, x, d, n, Z, g)
    for size in (1e-4, 1e-2, 1, 100, 1e4):
        b2 = b + size * rng.normal(size=2) * [1, 0]
        b2[1] -= b2[0] - b[0]
        q2 = np.r_[q[:2], b2]
        l = ll("Weibull", q2, th, x, d, n, Z, g)
        c = V.prove_gamma(
            x,
            np.where(d == 1, 0, -1),
            n * 1.0,
            Z,
            g,
            [V.Cause("Weibull", dp, b2, np.arange(2))],
            th,
            -l,
        )
        if c.gap is not None:
            pr += 1
            if here - l > 1e-6:
                bad += 1
                print("COLLINEAR", i, size, here - l, c.gap)
print("collinear: proven", pr, "wrong", bad)


def cr(p, t, x, k, g, tl):  # two exponential causes, entry by units
    r = np.exp(p)
    H = (x - tl) * r.sum()
    G = g.max() + 1
    D = np.bincount(g, k >= 0, G)
    HH = np.bincount(g, H, G)
    ev = sum((k == j).sum() * p[j] for j in (0, 1))
    if t < 1e-13:
        return ev - HH.sum()
    return ev + sum(
        np.sum(np.log1p(t * np.arange(int(a)))) - (a + 1 / t) * np.log1p(t * h)
        for a, h in zip(D, HH)
    )


v = w = 0
for i in range(16):
    rng = np.random.default_rng([6, i])
    g = np.repeat(np.arange(5), 4)
    wt = rng.gamma(1, 1, 5)
    T = rng.exponential(size=20) / wt[g] * 10
    tl = np.where(rng.random(20) < 0.5, rng.uniform(0, 5, 20), 0)
    x = tl + T + 0.01
    k = rng.integers(-1, 2, 20)
    e = np.array([None if a < 0 else "ab"[a] for a in k], object)
    if min((k == 0).sum(), (k == 1).sum()) < 2:
        continue
    try:
        m = CompetingRisksFrailty.fit(
            x,
            Z=np.zeros((20, 0)),
            e=e,
            groups=g,
            tl=tl,
            entry_selects="units",
            distribution={"a": sp.Exponential, "b": sp.Exponential},
        )
    except Exception as er:
        print(type(er).__name__, str(er)[:100])
        break
    if m.maximum != "verified":
        continue
    v += 1
    q = np.asarray(m.params, float)
    here = cr(np.log(q[:2]), q[-1], x, k, g, tl)
    sup = -1e9
    for s in ([0, 0, -3.0], [-2, -2, 0.0], [-3, -3, 2.0]):
        r = minimize(
            lambda a: -np.nan_to_num(
                cr(a[:2], np.exp(a[2]), x, k, g, tl), nan=-1e9, neginf=-1e9
            ),
            s,
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-12, maxiter=3000),
        )
        sup = max(sup, -r.fun)
    if abs(here + m.neg_ll()) > 1e-7:
        print("ll", here, m.neg_ll())
    if sup > here + 1e-6:
        w += 1
        print("CR WRONG", i, sup - here)
print("two causes, late entry by units: verified", v, "wrong", w)
