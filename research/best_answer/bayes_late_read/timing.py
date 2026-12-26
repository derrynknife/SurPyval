import numpy as np, surpyval as sp, time, warnings
from surpyval.bayes import LogLikelihood
from surpyval.bayes._lean import LeanLikelihood
from autograd import value_and_grad

warnings.simplefilter("ignore")
rng = np.random.default_rng(6)
n = 3000
g = 5 * rng.weibull(3, n)
e = g * rng.uniform(0.2, 0.98, n)
P = np.c_[rng.uniform(3, 7, 1500), np.exp(rng.uniform(0, 3, 1500))]
for tag, k in (("ordinary", 0), ("5 late", 5)):
    x = np.r_[g, np.full(k, 24.5)]
    tl = np.r_[e, np.full(k, 24.0)]
    c = np.r_[np.zeros(n, int), -np.ones(k, int)]
    d = sp.SurpyvalData(x, c, tl=tl)
    L = LogLikelihood(sp.Weibull, d)
    s = time.perf_counter()
    L(P)
    a = time.perf_counter() - s
    f = value_and_grad(LeanLikelihood(sp.Weibull, d))
    s = time.perf_counter()
    for p in P[:200]:
        f(p)
    b = time.perf_counter() - s
    s = time.perf_counter()
    m = sp.Weibull.fit_bayes(
        x,
        c,
        tl=tl,
        priors={
            "alpha": sp.Gamma.from_params([4, 0.7]),
            "beta": sp.Gamma.from_params([2, 0.4]),
        },
        method="grid",
    )
    print(
        tag,
        "grid of 1500 points",
        round(a, 2),
        "200 slopes",
        round(b, 2),
        "fit",
        round(time.perf_counter() - s, 2),
        m.sf([5.0]),
    )
