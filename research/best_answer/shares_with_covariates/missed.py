"""Step 4: what the package's mixture cure fit says where a search from many
starts finds a higher likelihood, the covariates being numbers.
Usage: missed.py LAW N COLUMNS SEED COUNT."""
import sys
import warnings
import numpy as np
import surpyval as sp
from own import sample, search

law, n, p, seed, count = sys.argv[1], *map(int, sys.argv[2:6])
rng = np.random.default_rng([seed, n, p, len(law)])
F = sp.MixtureCure(getattr(sp, law))
LIFE = {"Exponential": "failure_rate", "Weibull": "alpha", "LogNormal": "mu",
        "LogLogistic": "alpha", "Gamma": "beta"}[law]
tally, k = {}, 0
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
            tally["refused"] = tally.get("refused", 0) + 1
            continue
    stops = search(d, seed=k, count=10)
    inside = [v for v, q in stops if np.abs(q).max() < 12]
    said = m.maximum
    if inside and inside[0] > -m._neg_ll + 1e-5:
        said += ", a higher peak inside"
    elif stops[0][0] > -m._neg_ll + 1e-5:
        said += ", higher at an end"
    tally[said] = tally.get(said, 0) + 1
print(law, n, p, dict(sorted(tally.items())), flush=True)
