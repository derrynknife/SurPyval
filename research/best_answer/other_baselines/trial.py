"""The cover on drawn samples: cells, wedges, time."""
import sys, time
import numpy as np
from scipy.optimize import minimize
from surpyval.univariate.regression import _baseline_cover as B
cases = [("hazard","normal",1),("hazard","normal",0),("hazard","logistic",1),("hazard","largest",0),("odds","normal",1),("odds","smallest",1),("odds","smallest",0),("odds","largest",0)]
def sample(rng, n, log, p=2, left=False):
    Z = np.c_[rng.normal(size=n), rng.integers(0, 2, n)][:, :p]
    x = 10*rng.weibull(2, n)*np.exp(-.3*Z[:, 0])+.1; k = (rng.random(n) < .3)*1
    if left: k = np.where(rng.random(n) < .2, 2, k)
    return (np.log(x) if log else x), Z, k
def best(p):
    f = lambda q: -p.highest(np.array([q]))[0][0] if q[1] > 0 else 1e300
    r = minimize(f, [0., 1.], method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13))
    r = minimize(f, r.x, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-13))
    for h in (1e-4, 1e-5):
        # Newton's steps by differences
        E = np.eye(2)*h; F = lambda d: f(r.x+d)
        g = np.array([(F(E[i])-F(-E[i]))/(2*h) for i in range(2)])
        H = np.array([[(F(E[i]+E[j])-F(E[i]-E[j])-F(E[j]-E[i])+F(-E[i]-E[j]))/(4*h*h) for i in range(2)] for j in range(2)])
        to = r.x-np.linalg.solve(H, g)
        if f(to) <= r.fun: r.x, r.fun = to, f(to)
    return r.x, p.highest(r.x[None])[1].gamma[0]
if __name__ == "__main__":
    np.seterr(all="ignore")
    for link, law, log in cases:
        for n, left in ((30,0),(30,1),(200,0)):
            rng = np.random.default_rng(1)
            out = []
            for rep in range(3):
                y, Z, k = sample(rng, n, log, 1+rep % 2, left)
                p = B.Problem(link, law, y, Z, k, np.ones(n))
                t, g = best(p)
                s = time.perf_counter(); r = B.cover(p, t, g); s = time.perf_counter()-s
                out.append((r.done, r.cells, r.wedges, round(1e3*s), r.why, "%.1e" % r.above) + (() if r.higher is None else (np.round(r.higher[0],2),)))
            print(link, law, log, n, left, *out, sep="  ", flush=True)
