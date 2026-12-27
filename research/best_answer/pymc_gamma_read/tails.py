"""The Gamma and GeneralizedGamma tails of surpyval.pymc, value and slopes, a
row each: python tails.py NAME OUT (run in each tree)"""

import pickle
import sys
import time
import warnings

import numpy as np

warnings.simplefilter("ignore")
import pytensor
import pytensor.tensor as pt

from surpyval.pymc._logp import FAMILIES

rng = np.random.default_rng(5150)
name, n = sys.argv[1], 900


def E(a, b):
    return np.exp(rng.uniform(np.log(a), np.log(b), n))


if name == "Gamma":
    p = [E(0.05, 1e5), E(0.01, 100)]
    x = (
        p[0]
        / p[1]
        * np.where(
            rng.random(n) < 0.4,
            np.exp(rng.normal(0, 3 / np.sqrt(p[0] + 1))),
            E(1e-4, 1e4),
        )
    )
else:
    p = [
        rng.uniform(0, 3, n),
        E(0.03, 1.5),
        rng.choice(
            [
                0.0,
                1e-4,
                -1e-3,
                0.05,
                -0.09,
                0.1,
                0.11,
                -0.2,
                0.5,
                -0.7,
                1.0,
                -1.3,
                2.0,
            ],
            n,
        ),
    ]
    x = np.exp(p[0] + p[1] * rng.normal(0, 1, n) * rng.choice([1, 8, 40], n))
v = [pt.dvector() for _ in p]
fam = FAMILIES[name]
out = {}
for k in ("log_sf", "log_ff", "log_df"):
    s = time.time()
    t = getattr(fam, k)(pt, x, *v)
    f = pytensor.function(v, [t, *pytensor.grad(t.sum(), v)])
    r = f(*p)
    print(
        name,
        k,
        "compile and first call",
        round(time.time() - s, 1),
        flush=True,
    )
    out[k] = np.column_stack(r)
pickle.dump((x, p, out), open(sys.argv[2], "wb"))
