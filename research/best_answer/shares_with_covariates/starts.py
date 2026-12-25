"""Step 4: starts of a mixture cure fit whose covariate is a number. Which of
a few starts lead to the highest peak that a search from many finds?
Usage: starts.py LAW N SEED COUNT."""
import sys
import warnings
import numpy as np
from scipy import optimize
from own import loglik, sample, search, size
import surpyval as sp

law, n, seed, count = sys.argv[1], *map(int, sys.argv[2:5])
rng = np.random.default_rng([seed, n, len(law)])
F = sp.MixtureCure(getattr(sp, law))
LIFE = {"Exponential": "failure_rate", "Weibull": "alpha", "LogNormal": "mu",
        "LogLogistic": "alpha", "Gamma": "beta"}[law]


def climb(d, p):
    f = lambda q: min(-loglik(d, q), 1e10)
    r = optimize.minimize(f, p, method="BFGS", options=dict(maxiter=300))
    return -r.fun, r.x


def logistic(y, X):
    f = lambda b: np.sum(np.logaddexp(0, np.where(y, -1, 1) * (X @ b))) + (
        1e-3 * b @ b)
    return optimize.minimize(f, np.zeros(X.shape[1])).x


def starts(d):
    e = d["kind"] == "o"
    X, ks, kl = np.c_[np.ones(n), d["Zs"]], 1, d["Zl"].shape[1]
    s0 = [] if law == "Exponential" else [0.3]
    b = logistic(e, X)
    y = np.log(d["x"])
    alone = np.linalg.lstsq(np.c_[np.ones(e.sum()), d["Zl"][e]], y[e],
                            rcond=None)[0]
    plain = climb(d | {"Zs": d["Zs"][:, :0]}, np.r_[
        40.0, np.log(d["x"].sum() / e.sum()), np.zeros(kl), s0])[1]
    # the life of the failures alone, the share a regression of who failed
    yield "failures", np.r_[b, alone + np.r_[0.3, np.zeros(kl)], s0]
    # no cured share: the plain regression, a share near 1 either way
    for t in (1.0, -1.0):
        yield f"plain{t:+.0f}", np.r_[2.0, t * 1.0 / d["Zs"].std(), plain[1:]]
    yield "plain+logit", np.r_[b[0] + 2, b[1:], plain[1:]]


tally, k, both = {}, 0, 0
total = 0
while k < count:
    d = sample(rng, "mix", law, n, continuous=True, on_life=bool(k % 2))
    e = d["kind"] == "o"
    if e.sum() < 4 or e.all() or d["Zs"].std() == 0:
        continue
    k += 1
    cov = {"lfp_p": [0]} | ({LIFE: [0]} if d["Zl"].shape[1] else {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = F.fit(d["x"], d["Zs"], c=(~e).astype(int), covariates=cov)
        except ValueError:
            continue
    total += 1
    got = {"package": -m._neg_ll}
    for name, p in starts(d):
        got[name] = climb(d, p)[0]
    top = max(max(got.values()), search(d, seed=k, count=8)[0][0])
    got["package, failures"] = max(got["package"], got["failures"])
    got["package, plain+-1"] = max(got["package"], got["plain+1"],
                                   got["plain-1"])
    got["package, plain+logit"] = max(got["package"], got["plain+logit"])
    got["package, failures, plain+-1"] = max(got["package, failures"],
                                             got["package, plain+-1"])
    for name, v in got.items():
        tally[name] = tally.get(name, 0) + (v < top - 1e-5)
print(law, n, seed, "fitted", total, "short of the highest found:", tally,
      flush=True)
