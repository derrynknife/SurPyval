"""The bounds solved directly of random regressions, with and without a
parameter held, beside the searches' (a line each: the case, ok or DIFF, and
the seconds of both). Usage, from the root: PYTHONPATH=. python
research/quick_bounds/direct_held_beside_search.py PART STOP (PART 0 to 3)."""

import sys
import numpy as np, warnings, time, surpyval as sp
from surpyval.univariate import _direct_lr as D
from surpyval.univariate.regression._likelihood_ratio import lr_search

warnings.simplefilter("ignore")
np.seterr(all="ignore")
part, stop = int(sys.argv[1]), int(sys.argv[2])
lm = sp.life_models
dd = lambda n: (
    sp.Distributional(getattr(sp, n)),
    dict(covariates={getattr(sp, n).parameter_names[0]: [0, 1]}),
)
M = {
    "EPH": (sp.ExponentialPH, {}),
    "RPH": (sp.PH(sp.Rayleigh), {}),
    "EAFT": (sp.AFT(sp.Exponential), {}),
    "RAFT": (sp.AFT(sp.Rayleigh), {}),
    "EALgll": (sp.AcceleratedLife(sp.Exponential, lm.GeneralLogLinear), {}),
    "WPH": (sp.WeibullPH, {}),
    "WAFT": (sp.WeibullAFT, {}),
    "LNAFT": (sp.LogNormalAFT, {}),
    "GPH": (sp.GumbelPH, {}),
    "LLPO": (sp.PO(sp.LogLogistic), {}),
    "LPO": (sp.LogisticPO, {}),
    "WALgll": (sp.AcceleratedLife(sp.Weibull, lm.GeneralLogLinear), {}),
    "WALp": (sp.AcceleratedLife(sp.Weibull, lm.Power), {}),
    "EALp": (sp.AcceleratedLife(sp.Exponential, lm.Power), {}),
    "EALey": (sp.AcceleratedLife(sp.Exponential, lm.Eyring), {}),
    "NALl": (sp.AcceleratedLife(sp.Normal, lm.Linear), {}),
    **{
        "D" + n: dd(n)
        for n in (
            "Normal",
            "Logistic",
            "Gumbel",
            "GumbelLEV",
            "LogNormal",
            "Weibull",
            "LogLogistic",
            "Exponential",
            "Rayleigh",
        )
    },
}
keys = list(M)
for seed in range(part, stop, 4):
    r = np.random.default_rng([77, seed])
    key = keys[seed % len(keys)]
    f, kw = M[key]
    k = 1 if key in ("WALp", "EALp", "EALey", "NALl") else 2
    n = int(r.choice([8, 20, 60]))
    Z = (
        r.choice([1.0, 1.5, 2.5], (n, k))
        if r.random() < 0.5 or k == 1
        else np.round(r.normal(size=(n, k)), 2) + r.choice([0, 20])
    )
    x = (
        np.round(
            10
            * r.weibull(r.choice([1.0, 2.5]), n)
            * np.exp(-0.3 * (Z[:, 0] - Z[:, 0].mean())),
            2,
        )
        + 0.1
    )
    x = np.c_[x, x]
    c = np.zeros(n, int)
    how = r.choice(["none", "right", "all", "seen"])
    if how == "right":
        c = (r.random(n) < 0.4).astype(int)
    if how == "all":
        c = r.choice([-1, 0, 1, 2], n)
    if how == "seen":
        c = r.choice([-1, 1], n)
    x[c == 2, 1] *= 1.4
    w = r.integers(1, 4, n) if r.random() < 0.4 else None

    def fit(fixed=None):
        return f.fit(x, Z=Z, c=c, n=w, fixed=fixed, **kw)

    try:
        m = fit()
        names = [
            q
            for q in m.parameter_names
            if q != getattr(m, "life_parameter", None)
        ]
    except Exception as e:
        print(seed, key, how, "refused", str(e)[:60])
        continue
    held = None
    if r.random() < 0.65:
        q = names[int(r.integers(len(names)))]
        v = float(m.params[list(m.parameter_names).index(q)])
        held = {q: round(v * r.choice([0.8, 1.2]), 3) or 0.1}
        try:
            m = fit(held)
        except Exception as e:
            print(seed, key, how, held, "refused", str(e)[:60])
            continue
    s = lr_search(m, True)
    got = s.solved() is not None
    if not got:
        print(seed, key, how, n, held, m.maximum, "NOT SOLVED", flush=True)
        continue
    al = float(r.choice([0.2, 0.05, 0.01]))
    z0 = Z[:2]
    at = np.quantile(x[:, 0], [0.2, 0.7])
    asks = {
        "sf": lambda m: m.cb(at, z0, on="sf", method="lr", alpha_ci=al),
        "q": lambda m: m.quantile_cb([0.1, 0.8], z0, method="lr", alpha_ci=al),
    }
    for q in names:
        if not held or q not in held:
            asks[q] = lambda m, q=q: m.param_cb(q, method="lr", alpha_ci=al)
    bad = []
    T = [0, 0]
    for a, g in asks.items():
        t = time.perf_counter()
        try:
            u = np.ravel(g(m))
        except Exception as e:
            bad.append((a, "ERR", str(e)[:80]))
            continue
        T[0] += time.perf_counter() - t
        old = D._LEAST_CRIT
        D._LEAST_CRIT = np.inf
        t = time.perf_counter()
        try:
            v = np.ravel(g(fit(held)))
        except Exception as e:
            v = None
        T[1] += time.perf_counter() - t
        D._LEAST_CRIT = old
        if v is None or not np.allclose(u, v, rtol=3e-6, atol=1e-12):
            bad.append((a, u.tolist(), None if v is None else v.tolist()))
    print(
        seed,
        key,
        how,
        n,
        held,
        al,
        m.maximum,
        "ok" if not bad else "DIFF",
        np.round(T, 2).tolist(),
        *bad,
        flush=True,
    )
