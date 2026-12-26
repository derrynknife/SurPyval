"""A shape next to 0: the sums of _gamma_series overflow, and an infinite sum
is then taken as a LOWER end.  prove_maximum says "proven" of a fit that is 4 lower
than another point of the region (both values enclosed by the package itself)."""
import numpy as np, warnings; warnings.simplefilter("ignore")
from surpyval.utils.box_proof import prove_maximum, evaluate
from surpyval.utils.enclosures import Iv, log
from surpyval.utils.enclosures_special import log_gammainc, log_gammaincc, _gamma_series
def terms(p):
    s = p[0] * 1e155
    return log_gammainc(p[0], Iv(2.0)) + 10.0 * s * (s - 0.6)
lo, hi = 1e-200, 1e-155
m = prove_maximum(terms, [lo], [lo], [hi], -np.inf)
print(m.status, m.gap, m.exists, m.only_one)
for a in (lo, hi):
    v = evaluate(terms, np.array([[a]]), np.array([[a]])).value; print(a, v.lo, v.hi)
prev=None
for k in range(-60,-200,-1):
    o=evaluate(lambda p:log_gammainc(p[0],Iv(2.0)),np.array([[10.**k]]),np.array([[10.**k]]),2)
    ok=(o.slope.lo[0,0]<=-0.0489<=o.slope.hi[0,0], o.bend.lo[0,0,0]<=-0.155<=o.bend.hi[0,0,0])
    if ok!=prev: print("a=1e%d"%k,"slope right",ok[0],"second right",ok[1]); prev=ok
