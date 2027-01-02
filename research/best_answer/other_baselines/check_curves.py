"""The curves of _baseline_curves against high precision, all along the table.
psi and its derivatives are worked out from closed forms in mpmath."""
import numpy as np
from mpmath import mp, mpf, exp, log, ncdf, npdf, log1p, expm1, taylor
from surpyval.univariate.regression import _baseline_curves as C
np.seterr(all="ignore")
def series(link, law, v):
    """psi, psi', .. psi''' at v by Taylor coefficients"""
    v = mpf(v)
    if law == "smallest": G = lambda x: -expm1(-exp(x)); S = lambda x: exp(-exp(x))
    elif law == "largest": G = lambda x: exp(-exp(-x)); S = lambda x: -expm1(-exp(-x))
    elif law == "logistic": G = lambda x: 1/(1+exp(-x)); S = lambda x: 1/(1+exp(x))
    else: G = ncdf; S = lambda x: ncdf(-x)
    lG = {"smallest": lambda x: log(G(x)) if x < 0 else log1p(-S(x)), "largest": lambda x: -exp(-x), "logistic": lambda x: -log1p(exp(-x)), "normal": lambda x: log(G(x)) if x < 0 else log1p(-S(x))}[law]
    lS = {"smallest": lambda x: -exp(x), "largest": lambda x: log(S(x)) if x > 0 else log1p(-G(x)), "logistic": lambda x: -log1p(exp(x)), "normal": lambda x: log(S(x)) if x > 0 else log1p(-G(x))}[law]
    f = (lambda x: log(-lS(x))) if link == "hazard" else (lambda x: lG(x)-lS(x))
    return [mp.diff(f, v, k, h=mpf(10)**-20) if k else f(v) for k in range(4)]
for (link, law) in C._SIDES:
    mp.dps = 120
    c = C.curve_of(link, law); worst = np.zeros(6); where = [0]*6
    steep = law in ("smallest", "largest")
    for v in np.r_[np.linspace(-63.7, 63.7, 41), np.linspace(-6, 6, 30)]:
        d = series(link, law, v)
        tru = [d[0], d[1], log(d[1]), d[2]/d[1], d[2], d[3]/d[1]-(d[2]/d[1])**2]
        a = np.array([v]); got = [*c.at(a), *c._second(a)]
        for i, (g, q) in enumerate(zip(got, tru)):
            e = abs(float((mpf(float(g[0]))-q)/max(1 if i in (0, 2, 3, 5) else mpf(10)**-300, abs(q))))
            if i == 5 and steep and abs(v) > 4: e = abs(float(q)) if (v > 0) == (law == "smallest") else e
            if e > worst[i]: worst[i] = e; where[i] = round(float(v), 1)
        # the table holds the values
        up, down, lam = (float(x[0]) for x in c.bends(a, a))
        assert up >= float(d[2]) and down >= -float(d[2]) and lam >= float(tru[5])-1e-13, (link, law, v)
    print(link, law, " ".join("%.1e@%s" % x for x in zip(worst, where)), flush=True)
