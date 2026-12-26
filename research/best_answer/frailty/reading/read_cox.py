"""Reader's trial of the Cox gamma frailty proof: own penalised partial likelihood and profile."""

import sys, warnings, numpy as np
from scipy.optimize import minimize
import surpyval as sp
from surpyval.univariate.regression.frailty import (
    _on_request as R,
    _cox_variance_proof as C,
)

warnings.simplefilter("ignore")
np.seterr(all="ignore")


def pl(eta, x, d, n, ties):
    r = np.exp(eta)
    s = 0.0
    gr = np.zeros(x.size)
    for t in np.unique(x[d == 1]):
        on = (x == t) & (d == 1)
        k = int(n[on].sum())
        S = (n * r)[x >= t].sum()
        T = (n * r)[on].sum()
        s += (n * eta)[on].sum()
        gr[on] += n[on]
        for l in range(k):
            f = l / k if ties == "efron" else 0.0
            den = S - f * T
            s -= np.log(den)
            gr -= np.where(x >= t, n * r, 0) / den
            gr[on] += f * (n * r)[on] / den
    return s, gr


def cD(D, nu):
    return (
        np.sum(np.log1p(np.arange(int(D)) / nu))
        - (D + nu) * np.log1p(D / nu)
        + D
        if D
        else 0.0
    )


def prof(t, x, Z, d, n, g, ties, p0):
    G = g.max() + 1
    p = Z.shape[1]
    if t <= 0:
        f = lambda b: (lambda v: (-v[0], -(v[1] @ Z)))(
            pl(Z @ b, x, d, n, ties)
        )
        if not p:
            return pl(np.zeros(x.size), x, d, n, ties)[0], p0
        r = minimize(
            f, np.zeros(p), jac=True, method="BFGS", options=dict(gtol=1e-9)
        )
        return -r.fun, p0
    nu = 1 / t
    D = np.bincount(g, n * d, G)

    def f(q):
        b, w = q[:p], q[p:]
        v, gr = pl(Z @ b + w[g], x, d, n, ties)
        v -= nu * np.sum(np.expm1(w) - w)
        gw = np.bincount(g, gr, G) - nu * np.expm1(w)
        return -v, -np.r_[gr @ Z, gw]

    r = minimize(
        f, p0, jac=True, method="BFGS", options=dict(gtol=1e-8, maxiter=2000)
    )
    r2 = minimize(
        f,
        r.x,
        jac=True,
        method="L-BFGS-B",
        options=dict(ftol=1e-15, gtol=1e-9),
    )
    r = r if r.fun <= r2.fun else r2
    return -r.fun + sum(cD(a, nu) for a in D), r.x


seed, count = int(sys.argv[1]), int(sys.argv[2])
T = dict(
    fits=0,
    verified=0,
    proven=0,
    wrong=0,
    small_gap=0,
    moved=0,
    moved_proven=0,
    moved_wrong=0,
    ll=0,
    refused=0,
    lower=0,
)
why = {}
for i in range(count):
    rng = np.random.default_rng([seed, i])
    G = int(rng.integers(3, 8))
    m = int(rng.integers(1, 5))
    g = np.repeat(np.arange(G), m)
    w = rng.gamma(1, 1, G) if rng.random() < 0.6 else np.ones(G)
    x = np.ceil(rng.exponential(size=g.size) / w[g] * rng.choice([4, 20, 200]))
    d = (rng.random(g.size) < 0.75) * 1
    n = (
        rng.integers(1, 3, g.size)
        if rng.random() < 0.25
        else np.ones(g.size, int)
    )
    p = int(rng.integers(0, 2))
    Z = rng.normal(size=(g.size, p))
    ties = ["efron", "breslow"][i % 2]
    if d.sum() < 3:
        continue
    try:
        mod = sp.CoxFrailty.fit(
            x, Z=Z if p else None, groups=g, c=1 - d, n=n, tie_method=ties
        )
    except Exception as e:
        T["refused"] += 1
        why[type(e).__name__ + str(e)[:60]] = 1
        continue
    if mod.maximum == "no finite maximum":
        why["nofinite"] = why.get("nofinite", 0) + 1
        continue
    T["fits"] += 1
    th = float(mod.theta)
    p0 = np.zeros(p + G)
    grid = {}
    best, q = prof(0.0, x, Z, d, n, g, ties, p0)
    bt = 0.0
    for t in np.geomspace(0.01, 200, 22):
        v, q = prof(t, x, Z, d, n, g, ties, q)
        if v > best:
            best, bt = v, t
    if bt > 0:
        for t in bt * np.linspace(0.6, 1.6, 21):
            v, q = prof(t, x, Z, d, n, g, ties, q)
            if v > best:
                best, bt = v, t
    here, _ = prof(th, x, Z, d, n, g, ties, p0)
    if abs(here - mod.log_likelihood) > 1e-6:
        T["ll"] += 1
        print("LL", i, here, mod.log_likelihood)
    if best > here + 1e-5:
        T["lower"] += 1
        print("LOWER PEAK", i, th, bt, best - here, mod.maximum)
    r = R.prove(mod)
    T["verified"] += mod.maximum == "verified"
    for gap, lab in ((mod.maximum_gap, "fit"), (r.gap, "request")):
        if gap is not None:
            T["proven"] += lab == "request"
            if best > here + gap + 1e-8 * (1 + abs(here)):
                T["wrong" if best > here + 1e-6 else "small_gap"] += 1
                print(lab, i, th, best - here, gap)
    if r.gap is None:
        why[r.reason] = why.get(r.reason, 0) + 1
    k = np.asarray(mod._fit_data["Z"], float)
    em = C._CoxFrailtyEM(
        mod._fit_data["x"],
        k - (n @ k) / n.sum() if p else k,
        mod._fit_data["c"],
        np.asarray(mod._fit_data["n"], float),
        mod._fit_data["inv"],
        int(max(mod._fit_data["inv"])) + 1,
        ties,
    )
    em.cox_beta = np.asarray(mod.beta, float).ravel()[:p]
    for size in (1e-3, 1e-2, 0.1, 1.0):
        t2 = th * np.exp(size * rng.choice([-1, 1])) if th > 0 else size * 0.1
        l2, _ = prof(t2, x, Z, d, n, g, ties, p0)
        c = C.cox_ceiling(em, t2, l2)
        T["moved"] += 1
        if c.gap is not None:
            T["moved_proven"] += 1
            short = max(best, here) - l2
            if short > c.gap + 1e-8 * (1 + abs(l2)):
                T["moved_wrong" if short > 1e-6 else "small_gap"] += 1
                print("MOVED", i, size, short, c.gap, t2)
print(T, why)
