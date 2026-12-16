# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
import sys

sys.path.insert(0, ".")
import warnings

warnings.simplefilter("ignore")
import inspect

import mpmath as mp
import numpy as np
from scipy.optimize import brentq, minimize_scalar

import surpyval
from surpyval.tests.conformance import registry as reg

print(surpyval.__file__)
c = reg.CASE_BY_NAME["GoelOkumoto"]
d = c.data()
m = c.fit(d)
print(inspect.signature(m._neg_ll))
p_hat = np.array(m.params, float)
nll_hat = float(m._neg_ll(p_hat))
x, i, cc = np.asarray(d["x"], float), np.asarray(d["i"]), np.asarray(d["c"])
# own NHPP likelihood: failures (c=0) contribute log iif; each unit's end of observation T (its c=1 row, else its last failure) contributes -Lambda(T)
F = x[cc == 0]
nF = F.size
sF = F.sum()
Ts = np.array([x[i == u].max() for u in np.unique(i)])


def nll(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return -(
        nF * np.log(a * b)
        - b * sF
        - a * np.sum(1 - np.exp(-np.multiply.outer(b, Ts)), axis=-1)
    )


print("own nll at fit", nll(*p_hat), "model", nll_hat)
nh = min(nll(*p_hat), nll_hat)


def prof_iif(v, t=50.0):
    g = lambda lb: (
        nll(v * np.exp(np.exp(lb) * t) / np.exp(lb), np.exp(lb))
        if True
        else nll(v * np.exp(np.exp(lb) * t) / np.exp(lb), np.exp(lb))
    )
    grid = np.linspace(np.log(1e-5), np.log(2), 4001)
    vals = g(grid)
    k = int(np.nanargmin(vals))
    r = minimize_scalar(
        g,
        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
        method="bounded",
        options={"xatol": 1e-13},
    )
    return 2 * (r.fun - nh), np.exp(r.x)


def prof_mtbf(v, t=50.0):
    return prof_iif(1.0 / v, t)


crit_new = 41.82145636476129
crit_old = 41.82145620298278
for name, fn, vals in (
    ("iif(50) two-sided upper", prof_iif, (0.3266651524, 0.2948520575)),
    ("mtbf(50) two-sided lower", prof_mtbf, (3.06123868, 3.391531362)),
):
    for v in vals:
        D, b = prof_iif(v) if fn is prof_iif else prof_mtbf(v)
        print(name, "at", v, "D=", D, "D-crit_new=", D - crit_new)
# the reference bound: first crossing of crit_new upward from the estimate
v_hat = (
    float(m.iif(50.0))
    if hasattr(m, "iif")
    else p_hat[0] * p_hat[1] * np.exp(-p_hat[1] * 50)
)
print("iif hat", v_hat)
vs = np.linspace(v_hat, 0.5, 401)
Ds = [prof_iif(v)[0] for v in vs]
k = next(j for j, D in enumerate(Ds) if D >= crit_new)
up = brentq(lambda v: prof_iif(v)[0] - crit_new, vs[k - 1], vs[k], xtol=1e-14)
print(
    "reference iif(50) upper at crit_new",
    up,
    " at crit_old",
    brentq(lambda v: prof_iif(v)[0] - crit_old, vs[k - 1], vs[k], xtol=1e-14),
)
print("reference mtbf(50) lower = 1/upper", 1 / up)
