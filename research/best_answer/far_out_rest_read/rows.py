"""An exact failure and others far out, one row, per family against 60 digits"""

import sys, numpy as np, warnings, mpmath as mp

warnings.simplefilter("ignore")
np.seterr(all="ignore")
sys.path.insert(0, "../rd/research/best_answer/pymc_late_read")
import reference as R, surpyval as sp
from autograd import grad
from collections import Counter

INF = np.inf
rng = np.random.default_rng(3)
C = Counter()
ex = {}
P = {
    "Weibull": (5.0, 8.0),
    "Exponential": (500.0,),
    "Rayleigh": (0.1,),
    "Gompertz": (1.2, 0.001),
    "Gumbel": (5.0, 1.2),
    "Normal": (5.0, 0.05),
    "LogNormal": (1.6, 0.008),
    "Gamma": (4.0, 700.0),
    "GeneralizedGamma": (1.6, 0.1, 0.5),
    "InverseGaussian": (5.0, 1e4),
    "BirnbaumSaunders": (0.01, 5.0),
    "Logistic": (5.0, 0.001),
    "LogLogistic": (5.0, 9000.0),
}
for name, p0 in P.items():
    d = getattr(sp, name)
    for early in (0, 1):
        if early and name in (
            "Weibull",
            "Exponential",
            "Rayleigh",
            "Gompertz",
            "Gumbel",
        ):
            continue
        for _ in range(25):
            p = tuple(
                v * float(np.exp(rng.normal(0, 0.15))) if i else v
                for i, v in enumerate(p0)
            )
            e = 24.0
            for k, (lo, hi, c, tl, tr) in {
                "exact": (e + 0.001, e + 0.001, 0, e, INF),
                "right": (e + 0.001, INF, 1, e, INF),
                "between": (e + 0.001, e + 0.01, 2, e, INF),
                "exact,window": (e + 0.001, e + 0.001, 0, e, e + 0.01),
                "right,window": (e + 0.001, e + 0.001, 1, e, e + 0.01),
                "left": (e, e + 0.001, -1, e, INF),
            }.items():
                r = (lo, hi if np.isfinite(hi) else lo, c, 1, tl, tr)
                if early:
                    f = (
                        (lambda v: 10 - v)
                        if name in R.REAL
                        else (lambda v: 10 / v if v != INF else 0.0)
                    )
                    r = (
                        f(r[1]),
                        f(r[0]),
                        -c if c < 2 else c,
                        1,
                        f(tr) if tr != INF else -INF,
                        f(tl),
                    )
                try:
                    want = R.with_slopes(lambda q: R.log_lik(name, [r], q), p)
                except Exception:
                    C[name, "no ref"] += 1
                    continue
                x = (
                    [[r[0], r[1]]]
                    if r[2] == 2
                    else [r[1] if r[2] == -1 else r[0]]
                )
                D = sp.SurpyvalData(
                    np.array(x), np.array([r[2]]), t=np.array([[r[4], r[5]]])
                )
                f = lambda v: -d._neg_ll_func(D, *v, 0, 0, 1)
                g = [float(f(np.array(p))), *grad(f)(np.array(p))]
                w = np.array(want)
                s = max(1, abs(w[0]))
                m = max(1, np.abs(w[1:]).max())
                okv = abs(g[0] - w[0]) < 1e-6 * s
                oks = bool(np.all(np.abs(np.array(g[1:]) - w[1:]) < 1e-4 * m))
                lab = (
                    "late" if not early else "early",
                    k,
                    "value ok" if okv else "VALUE OFF",
                    "slope ok" if oks else "SLOPE OFF",
                )
                C[(name, *lab)] += 1
                if not (okv and oks):
                    ex.setdefault(
                        (name, *lab),
                        (np.round(p, 5).tolist(), r, "want", want, "got", g),
                    )
for k, v in C.items():
    if "OFF" in str(k) or "ref" in str(k):
        print(v, k, ex.get(k, ""))
print(
    "right",
    sum(
        v for k, v in C.items() if "OFF" not in str(k) and "ref" not in str(k)
    ),
)
