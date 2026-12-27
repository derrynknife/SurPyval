"""How long value and slopes, and a short sampling, take: python sampling.py ROWS"""

import sys
import time
import warnings

import numpy as np

warnings.simplefilter("ignore")
import pymc as pm
import pytensor
import pytensor.tensor as pt

import surpyval as sp
from surpyval.pymc import censored_likelihood, log_likelihood

n = int(sys.argv[1])
rng = np.random.default_rng(12)
x = 5 * rng.weibull(2.5, n) + 0.05
tl = x * rng.uniform(0.1, 0.95, n)
c = rng.choice([0, 0, 1], n)
for tag, kw in {
    "no window": {},
    "late entry": {"tl": tl},
    "both ends": {"tl": tl, "tr": x + 4},
}.items():
    v = [pt.dscalar(q) for q in ("alpha", "beta")]
    t = log_likelihood(sp.Weibull, x=x, c=c, alpha=v[0], beta=v[1], **kw)
    f = pytensor.function(v, [t, *pytensor.grad(t, v)])
    f(5.0, 2.5)
    s = time.time()
    for _ in range(1000):
        f(5.0, 2.5)
    call = time.time() - s
    with pm.Model():
        a, b = pm.HalfNormal("a", 10), pm.HalfNormal("b", 5)
        censored_likelihood(sp.Weibull, x=x, c=c, alpha=a, beta=b, **kw)
        s = time.time()
        out = pm.sample(
            1000,
            tune=1000,
            chains=1,
            cores=1,
            random_seed=3,
            progressbar=False,
        )
    post = out.posterior
    print(
        pm.__version__,
        n,
        tag,
        "call ms",
        round(call, 3),
        "sample s",
        round(time.time() - s, 1),
        round(float(post["a"].mean()), 4),
        round(float(post["b"].mean()), 4),
        flush=True,
    )
