"""Zero-inflated (Z...) and distributional (D...) fits with covariates on the
life, on random truncated data, and what the cover says of each.

    python check_zeros.py FIRST LAST ZWeibull DNormal ...
"""

import sys
import time
import warnings

import numpy as np

import surpyval as sp
from surpyval.univariate.regression._covering import maximum_of

warnings.simplefilter("ignore")
LINKS = ("logit", "probit", "cloglog")


def data(seed, zeros, n=16):
    rng = np.random.default_rng([seed, 77])
    Z = np.round(rng.normal(size=(n, 1)), 1)
    x = 10 * np.exp(0.4 * Z[:, 0] + 0.5 * rng.normal(size=n))
    late = rng.random(n) < 0.6
    zero = ~late & (rng.random(n) < 0.5) & zeros
    ends = late & (rng.random(n) < 0.6)
    tl = np.where(late, x * rng.uniform(0.3, 0.95, n), -np.inf)
    tr = np.where(ends, x * rng.uniform(1.05, 3, n), np.inf)
    c = np.where(rng.random(n) < 0.25, 1, 0)
    c = np.where(late & (rng.random(n) < 0.1), -1, c)
    return np.where(zero, 0, x), Z, np.where(zero, 0, c), tl, tr


for name in sys.argv[3:]:
    zeros, law = name[0] == "Z", getattr(sp, name[1:])
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        x, Z, c, tl, tr = data(seed, zeros)
        if zeros:
            fitter, more = sp.ZeroInflated(law), {"f0": LINKS[seed % 3]}
            more = {"links": more}
        else:
            fitter = sp.Distributional(law)
            more = {"covariates": {law.parameter_names[0]: [0]}}
        start = time.perf_counter()
        try:
            model = fitter.fit(x, Z=Z, c=c, tl=tl, tr=tr, **more)
        except Exception as error:
            print(name, seed, type(error).__name__, str(error)[:90])
            continue
        fitted = time.perf_counter()
        found = maximum_of(model)
        end = time.perf_counter()
        again = ""
        if found.params is not None:
            there = -model.model.neg_ll(model.data, *found.params)
            again = f"there {there + model.neg_ll():.4g}"
        print(
            name,
            seed,
            model.maximum,
            "->",
            *found[:3],
            found.higher_by,
            again,
            found.why,
            f"{fitted - start:.2f}s {end - fitted:.2f}s",
            flush=True,
        )
