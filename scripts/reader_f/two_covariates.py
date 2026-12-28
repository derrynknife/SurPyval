"""Two binary covariates, each the same for all of a group: the limits of the
four least sets of groups whose hazards can grow, beside the model's."""

import sys, time, warnings, itertools, numpy as np, surpyval as sp
from scipy.optimize import minimize
from scipy.stats import chi2
from surpyval import CompetingRisksFrailty as C


def data(seed, ng=12, m=3):
    r = np.random.default_rng([77, seed])
    g = np.repeat(np.arange(ng), m)
    n = ng * m
    pat = r.permutation(
        np.array([[a, b] for a in (0, 1) for b in (0, 1)] * (ng // 4))
    )
    Z = pat[g].astype(float)
    u = r.gamma(2, 0.5, ng)[g]
    ta = (
        10
        * r.exponential(size=n)
        / (u * np.exp(0.5 * Z[:, 0] - 0.4 * Z[:, 1]))
    )
    tb = (
        14
        * r.exponential(size=n)
        / (u * np.exp(-0.3 * Z[:, 0] + 0.5 * Z[:, 1]))
    )
    t = np.minimum(ta, tb)
    e = np.where(ta < tb, "a", "b").astype(object)
    late = r.uniform(size=n) < 0.5
    late[::m] = True
    tl = np.where(late, t * r.uniform(0.2, 0.9, n), 0)
    c = t > 25
    t = np.where(c, np.maximum(25, tl * 1.1), t)
    e[c] = None
    return dict(x=t, e=e, Z=Z, groups=g, tl=tl)


def own(d):
    x, Z, g, tl = d["x"], d["Z"], d["groups"], d["tl"]
    ev = [np.array([q == k for q in d["e"]]) for k in "ab"]
    X = np.column_stack([np.ones(len(x)), Z])
    w = X.shape[1]
    ng = g.max() + 1
    D = np.bincount(g, (ev[0] | ev[1]).astype(float), ng)
    lx = np.log(x)
    lt = np.log(np.where(tl > 0, tl, 1.0))
    L = tl > 0

    def lse(a, ok):
        out = np.full(ng, -np.inf)
        np.logaddexp.at(out, g[ok], a[ok])
        return out

    def nll(v, shift=0.0):
        th = v[-1]
        ll = 0
        E = [
            X @ v[k * w : (k + 1) * w]
            + (0 if np.isscalar(shift) else shift[k])
            for k in (0, 1)
        ]
        for k in (0, 1):
            ll += np.sum(E[k][ev[k]])
        tot = np.logaddexp(*E)
        H = lse(tot + lx, x > 0)
        A = lse(tot + lt, L)
        t = np.exp(th)
        ll += (
            sum(np.sum(np.log1p(t * np.arange(int(q)))) for q in D)
            - np.sum((D + 1 / t) * np.logaddexp(0, th + H))
            + np.sum(np.logaddexp(0, th + A)) / t
        )
        return -ll if np.isfinite(ll) else 1e12

    return nll, X


def go(f, starts):
    b = None
    for s in starts:
        r = minimize(f, s, method="BFGS", options=dict(gtol=1e-7))
        r = minimize(
            f,
            r.x,
            method="Nelder-Mead",
            options=dict(
                maxiter=8000,
                maxfev=8000,
                adaptive=True,
                fatol=1e-10,
                xatol=1e-8,
            ),
        )
        r = minimize(f, r.x, method="BFGS", options=dict(gtol=1e-8))
        if b is None or r.fun < b.fun:
            b = r
    return b


WAYS = {
    "z1=0": (1, -1, 0),
    "z1=1": (0, 1, 0),
    "z2=0": (1, 0, -1),
    "z2=1": (0, 0, 1),
}
if __name__ == "__main__":
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        d = data(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = C.fit(**d, entry_selects="groups", distribution=sp.Exponential)
        nll, X = own(d)
        p = m.params
        st = np.r_[np.log(p[0]), p[1:3], np.log(p[3]), p[4:6], 0]
        F = go(
            nll, [np.r_[st[:-1], t] for t in (np.log(max(p[-1], 1e-3)), -1.0)]
        )
        lim = {
            k: 2
            * (
                go(
                    lambda v: nll(v, [200 * (X @ np.array(w, float))] * 2)
                    + 1e3
                    * np.sum(np.maximum(np.abs(v[:-1] - st[:-1]) - 25, 0)),
                    [np.r_[st[:-1], t] for t in (-2.0, 0.0, 1.5)],
                ).fun
                - F.fun
            )
            for k, w in WAYS.items()
        }
        al = 2 * (
            go(
                lambda v: nll(v, [200 * np.ones(len(X))] * 2)
                + 1e3 * np.sum(np.maximum(np.abs(v[:-1] - st[:-1]) - 25, 0)),
                [np.r_[st[:-1], t] for t in (-2.0, 0.0, 1.5)],
            ).fun
            - F.fun
        )
        t0 = time.time()
        some = m._limits_of_some()
        la = m._limit_deviance()
        t0 = time.time() - t0
        U = np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]])
        print(
            seed,
            "fit",
            round(m._neg_ll - F.fun, 7),
            "th",
            round(m.theta, 3),
            "all own %.3f pkg %.3f" % (al, la),
            "| own",
            {k: round(v, 3) for k, v in lim.items()},
            "| pkg",
            [
                (
                    ["".join(map(str, map(int, q))) for q in U if False]
                    or [int(z) for z in (w.at(U) > 1e-7).any(axis=0)],
                    round(D, 3),
                )
                for w, D in some
            ],
            "%.1fs" % t0,
            flush=True,
        )
        for a in (0.05, 0.01):
            c = chi2.ppf(1 - a, 1)
            mine = np.zeros(4, bool)
            for k, w in WAYS.items():
                if lim[k] <= c:
                    mine |= np.column_stack([np.ones(4), U]) @ np.array(w) > 0
            if al <= c:
                mine[:] = True
            got = m._open_at(U, a, "two-sided")
            if (mine != got).any():
                with warnings.catch_warnings(record=True) as ww:
                    warnings.simplefilter("always")
                    h = m.cb(
                        np.full(4, 5.0), U, on="Hf", method="lr", alpha_ci=a
                    )
                print(
                    "   DIFF",
                    a,
                    "own open",
                    mine.astype(int),
                    "pkg",
                    got.astype(int),
                    "upper",
                    h[:, 1],
                    [str(q.message)[:70] for q in ww],
                    flush=True,
                )
