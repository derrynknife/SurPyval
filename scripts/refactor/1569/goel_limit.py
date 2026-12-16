# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
"""GoelOkumoto: the region's upper extreme of iif(50), and the HPP limit."""

import sys

sys.path.insert(0, ".")
import warnings

warnings.simplefilter("ignore")
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from surpyval.tests.conformance import registry as reg

c = reg.CASE_BY_NAME["GoelOkumoto"]
d = c.data()
m = c.fit(d)
x, i, cc = np.asarray(d["x"], float), np.asarray(d["i"]), np.asarray(d["c"])
F = x[cc == 0]
nF = F.size
sF = F.sum()
Ts = np.array([x[i == u].max() for u in np.unique(i)])


def nll(a, b):
    # -log L; 1 - exp(-b T) by expm1 so that b -> 0 keeps its digits
    return -(
        nF * np.log(a * b)
        - b * sF
        + a * np.sum(np.expm1(-np.multiply.outer(b, Ts)), axis=-1)
    )


p = np.array(m.params, float)
nh = nll(*p)
print("nll_hat", nh, "model", float(m._neg_ll(p)))
crit = 41.82145636476129
# HPP limit (b -> 0, a b = lam): nll -> -(nF log lam - lam sum T)
lam = nF / Ts.sum()
D_hpp = 2 * (-(nF * np.log(lam) - lam * Ts.sum()) - nh)
print("HPP limit: lam_hat", lam, "deviance of the limit", D_hpp)
hpp = lambda l: 2 * (-(nF * np.log(l) - l * Ts.sum()) - nh)
up = brentq(lambda l: hpp(l) - crit, lam, 10 * lam, xtol=1e-15)
print("HPP limit own upper bound on its rate (= iif) at crit:", up)


def prof(v, t=50.0):
    g = lambda lb: nll(v * np.exp(np.exp(lb) * t) / np.exp(lb), np.exp(lb))
    grid = np.linspace(np.log(1e-15), np.log(2), 6001)
    vals = g(grid)
    k = int(np.nanargmin(vals))
    r = minimize_scalar(
        g,
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, 6000)]),
        method="bounded",
        options={"xatol": 1e-13},
    )
    return 2 * (r.fun - nh), np.exp(r.x)


for v in (0.2948520575, 0.326633105, 0.3266651524, 0.3270, up):
    D, b = prof(v)
    print(
        f"profile at iif={v:.10f}: D={D:.6f} (D-crit {D-crit:+.4g}) at b={b:.3g}"
    )


# along the boundary from the branch's point: for b, the a > a_hat with deviance = crit
def a_on_boundary(b):
    f = lambda la: 2 * (nll(np.exp(la), b) - nh) - crit
    lo = np.log(p[0])
    hi = lo + 40
    return (
        np.exp(brentq(f, lo, hi, xtol=1e-14)) if f(lo) < 0 < f(hi) else np.nan
    )


print("along the upper boundary (b, a, iif(50)):")
for b in (0.0082, 0.006, 0.004, 0.002, 1e-3, 1e-4, 1e-6, 1e-9):
    a = a_on_boundary(b)
    print(f"  b={b:.3g} a={a:.6g} iif={a*b*np.exp(-50*b):.7f}")
