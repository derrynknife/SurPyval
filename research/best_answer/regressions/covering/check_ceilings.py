"""The laws of surpyval.utils.covering_laws: value, slope, the bound on the
second derivative, and every row's planes against its value at random points.

    python check_ceilings.py LAW COVARIATES FIRST LAST
"""

import sys

import numpy as np
from samples import exact, sample

from surpyval.utils.covering_laws import LAWS, natural

np.seterr(all="ignore")
law, p, first, last = sys.argv[1], *map(int, sys.argv[2:5])
to = natural if law == "probit" else (lambda t: t)
points = 0
for seed in range(first, last):
    for kind in ("late", "end", "both"):
        rng = np.random.default_rng([seed, 7])
        D = sample(rng, 10, p, kind, law)
        M = LAWS[law](*D)
        d = p + 2
        for _ in range(3):
            t = np.r_[rng.normal(size=p + 1) * 3, np.exp(rng.normal())]
            a, b = exact(law, D, t), M.value(to(t))[0]
            assert abs(a - b) < 1e-10 * (1 + abs(a)), (
                "value",
                seed,
                kind,
                a,
                b,
            )
            t = to(t)
            h = 1e-6 * (1 + np.abs(t))
            g = [
                (M.value(t + q)[0] - M.value(t - q)[0]) / (2 * q.sum())
                for q in np.diag(h)
            ]
            assert np.allclose(g, M.gradient(t), rtol=1e-3, atol=1e-3), (
                "slope",
                seed,
                kind,
                g,
                M.gradient(t),
            )
            S = np.diag(0.2 * np.r_[np.ones(p + 1), t[-1]])
            up = M.above(t, S, 1.0)
            if up is not None:
                for _ in range(20):
                    w = rng.normal(size=d)
                    w *= rng.random() / np.linalg.norm(w)
                    low = np.linalg.eigvalsh(up - M.bend(t + S @ w)).min()
                    assert low > -1e-5 * np.abs(up).max(), ("bend", seed, low)
        for i in range(len(M.n)):
            one = LAWS[law](*(v[[i]] for v in (M.X, M.l, M.s, M.e, M.r, M.n)))
            C = 60
            T = rng.normal(size=(C, d + 1, d))
            T *= np.exp(rng.normal(size=(C, 1, 1)) * 1.5)
            fin = rng.random((C, d + 1)) < rng.choice([0.5, 1.0], size=(C, 1))
            fin[:, 0] = True
            T[..., -1] = np.abs(T[..., -1]) * (rng.random((C, d + 1)) < 0.75)
            T[..., :-1] *= np.where(fin, 1, rng.random((C, d + 1)) < 0.8)[
                ..., None
            ]
            if law == "probit":
                T[..., -1] *= np.exp(rng.normal(size=(C, 1)) * 2)
            mu, b = (T[..., :-1] @ one.G.T)[..., one.g], T[..., -1]
            w = rng.dirichlet(np.ones(d + 1) * 0.7, C)
            w = w / np.where(fin, w, 0).sum(1)[:, None]
            planes = one.ceilings(mu, b, fin, w)
            L = rng.dirichlet(np.ones(d + 1) * 0.5, (C, 60))
            whole = np.sum(L * fin[:, None], -1, keepdims=True)
            far = L * np.exp(rng.normal(size=(C, 60, 1)) * 3)
            L = np.where(fin[:, None], L / whole, far)
            P = np.einsum("ckv,cvd->ckd", L, T).reshape(-1, d)
            V = one.value(P).reshape(C, 60)
            noise = one.noise(P).reshape(C, 60)
            for t in planes:
                # (a row with no ceiling has 1e200 somewhere)
                gap = np.einsum("ckv,cv->ck", L, t) - V + noise
                ok = (P[:, -1] > 0).reshape(C, 60) & np.isfinite(V)
                ok &= (np.abs(t) < 1e100).all(1)[:, None]
                points += ok.sum()
                gap = np.where(ok, gap, np.inf)
                if gap.min() < 0:
                    c, k = np.unravel_index(np.argmin(gap), gap.shape)
                    print("BELOW", law, seed, kind, one.l, one.s, one.e, one.r)
                    print(gap.min(), V[c, k], T[c], fin[c])
                    sys.exit(1)
print(law, p, "covariates:", points, "points, none above a plane")
