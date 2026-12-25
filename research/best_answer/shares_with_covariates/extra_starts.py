"""Step 4: starts taken from the package's own answer, the life as it is and
the share's log odds at (a, +-t / sd) in one covariate at a time. How many
samples are left short of the highest value that any search here finds?
Usage: extra_starts.py LAW N COLUMNS SEED COUNT."""
import sys
import warnings
import numpy as np
from scipy import optimize
import surpyval as sp
from own import loglik, sample, search

law, n, p, seed, count = sys.argv[1], *map(int, sys.argv[2:6])
rng = np.random.default_rng([seed, n, p, len(law)])
F = sp.MixtureCure(getattr(sp, law))
LIFE = {"Exponential": "failure_rate", "Weibull": "alpha",
        "LogNormal": "mu"}[law]


def climb(d, q):
    f = lambda q: min(-loglik(d, q), 1e10)
    return -optimize.minimize(f, q, method="BFGS",
                              options=dict(maxiter=200, gtol=1e-4)).fun


tally, k, total = {}, 0, 0
while k < count:
    d = sample(rng, "mix", law, n, continuous=True)
    if p > 1:
        d["Zs"] = np.c_[d["Zs"], np.round(rng.normal(size=(n, p - 1)), 2)]
    d["Zl"] = d["Zs"] if k % 2 else d["Zs"][:, :0]
    e = d["kind"] == "o"
    if e.sum() < 4 + p or e.all():
        continue
    k += 1
    cov = {"lfp_p": list(range(p))}
    if d["Zl"].shape[1]:
        cov[LIFE] = cov["lfp_p"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = F.fit(d["x"], d["Zs"], c=(~e).astype(int), covariates=cov)
        except ValueError:
            continue
    total += 1
    v = dict(zip(m.parameter_names, m.params))
    life = v[LIFE] if law == "LogNormal" else (
        -np.log(v[LIFE]) if law == "Exponential" else np.log(v[LIFE]))
    lc = [-v.get(f"{LIFE}_coef_{j}", 0) for j in range(d["Zl"].shape[1])]
    shape = {"Exponential": [], "Weibull": [np.log(v.get("beta", 1))],
             "LogNormal": [-np.log(v.get("sigma", 1))]}[law]
    sd, mean = d["Zs"].std(axis=0), d["Zs"].mean(axis=0)
    got = {"package": -m._neg_ll}
    for a, t in ((2, 1), (0, 2), (2, 4), (0, 6)):
        best = got["package"]
        for j in range(p):
            for s in (1, -1):
                c = np.zeros(p); c[j] = s * t / sd[j]
                best = max(best, climb(d, np.r_[a - c @ mean, c, life, lc,
                                                shape]))
        got[f"a={a} t={t}"] = best
    names = list(got)[1:]
    for i in range(4):
        for j in range(i):
            got[names[j] + " and " + names[i]] = max(got[names[j]],
                                                     got[names[i]])
    top = max(max(got.values()), search(d, seed=k, count=8)[0][0])
    for name, w in got.items():
        tally[name] = tally.get(name, 0) + int(w < top - 1e-4)
print(law, n, p, "fitted", total, tally, flush=True)
