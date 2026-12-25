"""What the package says of `life_only.md`'s regressions against a search of its own: the likelihood written with
scipy's laws in the parameters as they are, from many starts. Seeds and counts fixed before the run.
Usage: python check_life_package.py SEED COUNT"""

import sys
import warnings

import numpy as np
import surpyval as sp
from scipy import stats
from scipy.optimize import minimize

SEED, COUNT = int(sys.argv[1]), int(sys.argv[2])
A = {
    "Weibull": (lambda l, s: stats.weibull_min(s, scale=np.exp(l)), "alpha"),
    "Exponential": (lambda l, s: stats.expon(scale=np.exp(-l)), "failure_rate"),
    "LogNormal": (lambda l, s: stats.lognorm(s, scale=np.exp(l)), "mu"),
    "LogLogistic": (lambda l, s: stats.fisk(s, scale=np.exp(l)), "alpha"),
    "Gamma": (lambda l, s: stats.gamma(s, scale=np.exp(-l)), "beta"),
    "Normal": (lambda l, s: stats.norm(l, s), "mu"),
    "Logistic": (lambda l, s: stats.logistic(l, s), "mu"),
    "Gumbel": (lambda l, s: stats.gumbel_l(l, s), "mu"),
    "GumbelLEV": (lambda l, s: stats.gumbel_r(l, s), "mu"),
}
AGE = ("Normal", "Logistic", "Gumbel", "GumbelLEV")


def own(law, x, Z, c, tl):
    make = A[law][0]
    X = np.c_[np.ones(len(Z)), Z]

    def fun(v):
        with np.errstate(all="ignore"):
            d = make(X @ v[:-1], np.exp(v[-1]))
            lo, hi = x.T
            ranges = np.where(d.cdf(lo) > 0.5, d.sf(lo) - d.sf(hi), d.cdf(hi) - d.cdf(lo))
            ll = np.select([c == 0, c == 1, c == -1], [d.logpdf(lo), d.logsf(lo), d.logcdf(lo)], np.log(ranges))
            if tl is not None:
                ll = ll - d.logsf(tl)
        out = -float(np.sum(ll))
        return out if np.isfinite(out) else 1e10

    return fun


tally, against = {}, 0
for law_i, law in enumerate(A):
    for k in range(COUNT):
        rng = np.random.default_rng([SEED, law_i, k])
        n, p = int(rng.integers(8, 25)), int(rng.integers(1, 3))
        kind = ["exact", "running", "all", "entry"][k % 4]
        Z = np.where(rng.random(p) < 0.5, rng.normal(size=(n, p)).round(2), rng.integers(0, 2, (n, p)))
        t = 10 * rng.weibull(1.7, n) * np.exp(-0.4 * Z.sum(1)) + 0.05
        t = (np.log(t) * 5 if law in AGE else t).round(2) + 0.01
        codes = {"exact": (0,), "running": (0, 1), "all": (0, 1, -1, 2), "entry": (0, 1)}[kind]
        c = rng.choice(codes, n)
        x = np.c_[t, np.where(c == 2, t + rng.exponential(2, n).round(2) + 0.1, t)]
        tl = None
        if kind == "entry":
            tl = t - rng.exponential(2, n) - 0.01 if law in AGE else t * rng.uniform(0, 0.9, n)
        given = dict(c=c, **({} if tl is None else {"tl": tl}))
        ages = x if np.any(c == 2) else x[:, 0]
        latency = getattr(sp, law)
        fits = {"dist": lambda: sp.Distributional(latency, covariates={A[law][1]: list(range(p))}).fit(ages, Z, **given)}
        if law not in AGE:
            fits["aft"] = lambda: sp.AFT(latency).fit(ages, Z, **given)
        fun, best = own(law, x, Z, c, tl), None
        for name, fit in fits.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    m = fit()
                    said, ll = m.maximum, -m.neg_ll()
                except ValueError as e:
                    said, ll = type(e).__name__, None
            if ll is not None and best is None:
                y = np.log(t) if law not in AGE else t
                sign = -1 if law in ("Exponential", "Gamma") else 1
                starts = [np.r_[sign * y.mean() + rng.normal(), rng.normal(size=p), rng.normal()] for _ in range(12)]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    ends = [minimize(fun, s, method="Nelder-Mead", options=dict(maxiter=3000, fatol=1e-10, xatol=1e-8)) for s in starts]
                    ends.sort(key=lambda r: r.fun)
                    best = -min(ends[0].fun, minimize(fun, ends[0].x, method="BFGS").fun)
            if said == "verified" and (best > ll + 1e-6 or best < ll - 1e-3):
                against += 1
                print("DIFFERS", law, name, kind, k, ll, best, flush=True)
            key = (law, name, kind)
            tally.setdefault(key, {}).setdefault(said, 0)
            tally[key][said] += 1
for key, value in tally.items():
    print(*key, value)
print("differs:", against)
