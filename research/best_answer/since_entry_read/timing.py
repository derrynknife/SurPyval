import numpy as np, surpyval as sp, time, warnings
from autograd import grad

warnings.simplefilter("ignore")
rng = np.random.default_rng(3)
n = 100_000


def T(f, k=5):
    f()
    a = []
    for _ in range(k):
        s = time.perf_counter()
        f()
        a.append(time.perf_counter() - s)
    return round(min(a) * 1e3, 1)


z = rng.normal(size=(n, 2))
for tag, steep in (
    ("ordinary, entries early", 0),
    ("ordinary, entries late (sum>1e5)", 1),
    ("10 steep", 2),
):
    g = 5 + 1 * np.log(rng.exponential(size=n) * 1.0)
    e = g - rng.exponential(1.0, n)
    if steep >= 1:
        u = rng.uniform(3, 6.5, n)
        g = 5 + np.log(np.exp(u - 5) + rng.exponential(size=n))
        e = u
    c = np.zeros(n, int)
    if steep == 2:
        e[:10] = 20.0
        g[:10] = 21.0
        c[:10] = -1
    d = sp.SurpyvalData(g, c, tl=e)
    d.add_covariates(z)
    p = np.array([5.0, 1.0])
    f = lambda v: sp.Gumbel._neg_ll_func(d, *v, 0, 0, 1)
    h = lambda v: sp.GumbelPH.neg_ll(d, *v)
    q = np.array([5.0, 1.0, 0.0, 0.0])
    s = time.perf_counter()
    m = sp.Gumbel.fit(g, c=c, tl=e)
    a = time.perf_counter() - s
    s = time.perf_counter()
    mr = sp.GumbelPH.fit(g, Z=z, c=c, tl=e)
    b = time.perf_counter() - s
    print(
        tag,
        "windows",
        round(float(np.exp(e - 5).sum())),
        "ll ms",
        T(lambda: f(p)),
        "grad",
        T(lambda: grad(f)(p)),
        "| PH ll",
        T(lambda: h(q)),
        "grad",
        T(lambda: grad(h)(q)),
        "| fits s",
        round(a, 2),
        round(b, 2),
        m.params,
        m.neg_ll(),
        m.maximum,
        mr.maximum,
        round(mr.neg_ll(), 4),
    )
