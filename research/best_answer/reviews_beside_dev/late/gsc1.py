import numpy as np, surpyval as sp
r = np.random.default_rng([9072, 0]); u = r.gamma(2, .5, 20); g = np.repeat(np.arange(20), 3)
x = np.log1p(.1 * r.exponential(1, 60) / (u[g] * .05)) / .1
for unit in (1, 1e5):
    m = sp.Frailty(sp.Gompertz).fit(x * unit, groups=g)
    p = sp.Gompertz.fit(x * unit); print(unit, m.params, m.maximum, m.neg_ll() - 60 * np.log(unit), "| no frailty", p.params, p.maximum)
