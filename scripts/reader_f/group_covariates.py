"""Several covariates, each the same for all of a group: the least sets of
groups that can grow, by brute force, and their limits.

python group_covariates.py P CONTINUOUS GROUPS FIRST LAST LIMITS
"""

import sys, time, warnings, itertools, numpy as np, surpyval as sp
from surpyval import CompetingRisksFrailty as C
from two_covariates import own, go
from surpyval.univariate.competing_risks.regression import (
    _growing_groups as GG,
)


def data(seed, p, cont, ng, m=3):
    r = np.random.default_rng([88, seed, p, cont, ng])
    g = np.repeat(np.arange(ng), m)
    n = ng * m
    P = (
        r.normal(size=(ng, p)).round(2)
        if cont
        else r.integers(0, 2, (ng, p)).astype(float)
    )
    Z = P[g]
    b1, b2 = 0.4 * r.normal(size=(2, p))
    u = r.gamma(2, 0.5, ng)[g]
    ta = 10 * r.exponential(size=n) / (u * np.exp(Z @ b1))
    tb = 12 * r.exponential(size=n) / (u * np.exp(Z @ b2))
    t = np.minimum(ta, tb)
    e = np.where(ta < tb, "a", "b").astype(object)
    late = r.uniform(size=n) < 0.5
    late[::m] = True
    tl = np.where(late, t * r.uniform(0.2, 0.9, n), 0)
    c = t > 25
    t = np.where(c, np.maximum(25, tl * 1.1), t)
    e[c] = None
    return dict(x=t, e=e, Z=Z, groups=g, tl=tl)


def brute(d):
    U = np.unique(np.column_stack([np.ones(len(d["x"])), d["Z"]]), axis=0)
    q = U.shape[1]
    out = {}
    for s in itertools.combinations(range(len(U)), q - 1):
        _, sv, V = np.linalg.svd(U[list(s)])
        if sv[-1] < 1e-9:
            continue
        w = V[-1]
        v = U @ w
        for sg in (1, -1):
            if (sg * v > -1e-9).all():
                f = sg * v
                out[tuple(np.flatnonzero(f > 1e-9))] = (
                    sg * w / f[f > 1e-9].min()
                )
    return U, out


if __name__ == "__main__":
    p, cont, ng, a, b, lims = map(int, sys.argv[1:7])
    for seed in range(a, b):
        d = data(seed, p, cont, ng)
        try:
            with warnings.catch_warnings(record=True) as w0:
                warnings.simplefilter("always")
                m = C.fit(
                    **d, entry_selects="groups", distribution=sp.Exponential
                )
        except ValueError as e:
            print(seed, "fit", str(e)[:60])
            continue
        if m.maximum == "no finite maximum":
            print(seed, "no finite maximum")
            continue
        U, rays = brute(d)
        t = time.time()
        ways, every = GG.ways_to_grow(m._lik)
        t1 = time.time() - t
        got = {
            tuple(np.flatnonzero((w.at(U[:, 1:]) > 1e-7).any(axis=0)))
            for w in ways
        }
        line = [
            seed,
            "patterns",
            len(U),
            "brute sets",
            len(rays),
            "pkg",
            len(got),
            "all" if every else "CAP",
            (
                "same"
                if got == set(rays)
                else "DIFF missing %d extra %d"
                % (len(set(rays) - got), len(got - set(rays)))
            ),
            "%.1fs" % t1,
        ]
        if lims and every:
            t = time.time()
            some = m._limits_of_some()
            t2 = time.time() - t
            n, X = own(d)
            q = p + 1
            pr = m.params
            st = np.r_[
                np.log(pr[0]), pr[1:q], np.log(pr[q]), pr[q + 1 : 2 * q], 0
            ]
            F = go(n, [np.r_[st[:-1], np.log(max(pr[-1], 1e-3))]])
            wm = 0
            det = []
            for w, D in some:
                k = tuple(np.flatnonzero((w.at(U[:, 1:]) > 1e-7).any(axis=0)))
                r = rays[k]
                L = 2 * (
                    go(
                        lambda v: n(v, [200 * (X @ r)] * 2)
                        + 1e3
                        * np.sum(np.maximum(np.abs(v[:-1] - st[:-1]) - 25, 0)),
                        [np.r_[st[:-1], th] for th in (-2.0, 0.5)],
                    ).fun
                    - F.fun
                )
                det.append((round(D, 3), round(L, 3)))
            line += [
                "limits %.1fs" % t2,
                "pkg above mine by >.01:",
                [z for z in det if z[0] > z[1] + 0.01],
                "below:",
                [z for z in det if z[0] < z[1] - 0.01],
                len(det),
            ]
        elif not lims:
            t = time.time()
            with warnings.catch_warnings(record=True) as ww:
                warnings.simplefilter("always")
                h = np.ravel(m.cb([5.0], [d["Z"][0]], on="Hf", method="lr"))
            line += [
                "cb %.0fs" % (time.time() - t),
                h,
                [str(x.message)[:75] for x in ww],
            ]
        print(*line, flush=True)
