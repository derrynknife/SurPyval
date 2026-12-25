"""The examples in README.md, the likelihood in 50 digits."""
import mpmath as mp, numpy as np
from test_late import *
mp.mp.dps = 50; m = mp.mpf
def L50(D, b, c, age=None):
    """LogNormal, of y = log age; age = (y, l) as exact ages"""
    t = m(0); Sf = lambda z: mp.erfc(z/mp.sqrt(2))/2; b = m(b)
    for i in range(len(D.y)):
        u = mp.fsum(m(float(x))*m(str(v)) for x, v in zip(D.X[i], c)); z = b*mp.log(m(age[0][i]))+u; e = 1 if D.new[i] else Sf(b*mp.log(m(age[1][i]))+u)
        t += (mp.log(b)-z*z/2-mp.log(2*mp.pi)/2 if D.d[i] else mp.log(Sf(z)))-mp.log(e)
    return t
def data(d, y, l, Z): return Data(d, np.log(y), [np.log(v) if v else -inf for v in l], np.column_stack([np.ones(len(y)), Z])), (y, l)
rng = np.random.default_rng(0)
def best(D, n=40):
    q = D.X.shape[1]; return climb(D, "probit", charts(D, "probit", 1)[2], [np.r_[rng.uniform(-3, 2), rng.normal(0, 2, q)*np.r_[1, np.ones(q-1)]+np.r_[2, np.zeros(q-1)]] for _ in range(n)])
print("1. running units, no rise from the flat law, and yet a maximum")
D, a = data([1, 1, 0, 1, 0, 1], [5, 11, 28, 8, 13, 12], [3, 10, 11, 6, 9, 10], [0, 1, 1, 0, 1, 0]); r = flat_probit(D); print("   B between", r[0], r[1], "k", r[2], "slope", slope(D, "probit", r[2]), verdict(D, "probit")); L, (b, c) = best(D); print("   best", L, "at b", b, "c", c); print("   in 50 digits at b 1.087, c 0.353, -3.325:", mp.nstr(L50(D, "1.087", ("0.353", "-3.325"), a), 15))
print("2. a unit watched from new, and yet a flat law to beat")
for f in (11, 12, 14, 20):
    D, a = data([1, 1, 1, 0], [f, f, f, 20], [10, 10, 9, 0], [0, 1, 0, 2]); v = verdict(D, "probit"); r = flat_probit(D)
    L, at = best(D); print("   failed at", f, "B", v[1], v[0], v[2], "k", r[2], "best found", L, "at b", at[0], "c", at[1])
