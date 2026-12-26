import numpy as np, warnings, surpyval as sp, autograd.numpy as anp
from surpyval.univariate.regression._likelihood import regression_neg_ll

x = np.array([4, 5, 5.5, 6, 24.2])
c = np.array([0, 0, 0, 1, -1])
tl = [-np.inf] * 4 + [24.0]
z = np.array([[0.1], [0.5], [-0.3], [0.2], [0]])


def run(tag, f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            r = f()
        except Exception as e:
            r = f"{type(e).__name__}: {str(e)[:250]}"
    print(tag, r, [str(a.message)[:100] for a in w][:3])


# own regression model without hf
class M:
    dist = sp.Gumbel
    support = (-np.inf, np.inf)

    def log_sf(s, x, Z, *p):
        return -anp.exp((x - p[0]) / p[1])

    def log_df(s, x, Z, *p):
        return (x - p[0]) / p[1] - anp.log(p[1]) + s.log_sf(x, Z, *p)

    def log_ff(s, x, Z, *p):
        return anp.log(-anp.expm1(s.log_sf(x, Z, *p)))

    def ff(s, x, Z, *p):
        return -anp.expm1(s.log_sf(x, Z, *p))


d = sp.SurpyvalData(x, c, t=np.column_stack([tl, [np.inf] * 5]))
d.add_covariates(z)
run("own regression, no hf", lambda: regression_neg_ll(M(), d, 5.6, 0.8))


# CustomDistribution
def Hf(x, m, s):
    return anp.exp((x - m) / s)


run(
    "custom Hf",
    lambda: (lambda m: (m.params, m.neg_ll(), m.maximum))(
        sp.CustomDistribution(
            "G", Hf, ["m", "s"], [(None, None), (0, None)], (-np.inf, np.inf)
        ).fit(x, c=c, tl=tl)
    ),
)


def Hw(x, a, b):
    return anp.exp(b * x) * a - a


cu = sp.CustomDistribution(
    "Gz", Hw, ["a", "b"], [(0, None), (0, None)], (0, np.inf)
)
run(
    "custom Gompertz",
    lambda: (lambda m: (m.params, m.neg_ll(), m.maximum))(
        cu.fit(x, c=c, tl=[0] * 4 + [24.0])
    ),
)
run(
    "custom Gompertz PH",
    lambda: (lambda m: (m.params, m.neg_ll(), m.maximum))(
        sp.PH(cu).fit(x, Z=z, c=c, tl=[0] * 4 + [24.0])
    ),
)
# a user's subclass with own log_sf, count who is asked
G = type(sp.Gumbel)


class Mine(G):
    asked = []

    def log_sf(self, x, *p):
        self.asked.append("log_sf")
        return -anp.exp((x - p[0]) / p[1])

    def hf(self, x, *p):
        self.asked.append("hf")
        return anp.exp((x - p[0]) / p[1]) / p[1]


import inspect

print(inspect.signature(G.__init__))
g = (
    Mine("Mine")
    if len(inspect.signature(G.__init__).parameters) == 2
    else Mine()
)
dd = sp.SurpyvalData(
    np.array([4, 5, 28.7001]),
    np.array([0, 0, -1]),
    t=np.array([[-np.inf, np.inf]] * 2 + [[28.7, np.inf]]),
)
for obj in (g, sp.Gumbel):
    Mine.asked.clear()
    run("subclass", lambda: float(obj._neg_ll_func(dd, 5.0, 0.6, 0, 0, 1)))
    print(Mine.asked)


# subclass overriding the likelihood window
class W(G):
    def ll_interval_or_truncated(self, xl, xr, n, *p):
        W.n += 1
        return super().ll_interval_or_truncated(xl, xr, n, *p) * 1.0


W.n = 0
w = W("W") if len(inspect.signature(G.__init__).parameters) == 2 else W()
run("own window", lambda: (float(w._neg_ll_func(dd, 5.0, 0.6, 0, 0, 1)), W.n))
