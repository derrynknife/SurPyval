"""Seed 135 of check_gf.py: the best GeneralizedGamma is next to the Normal,
past the far end of the profile search (k = e^11). The slope into the
GeneralizedF has to be taken at the best member, not at the search's end."""
import numpy as np

from concave import LogF, LogGamma, best, mirror
from data import ordinary
from decide import cut_above, cut_below
from rises import f_from_gamma

rng = np.random.default_rng([20261228, 135])
R = ordinary(rng)
print("units", len(R[0]), "running", int(np.isposinf(R[1]).sum()))
Q = np.array([0.002, 0.004, 0.01, 0.02, 0.03, 0.05, 0.1])
up, dn = best(LogGamma(Q**-2.0), R)[0], best(LogGamma(Q**-2.0), mirror(R))[0]
for q, a, b in zip(Q, up, dn):
    print(f"Q = +-{q}: {a:.9f} {b:.9f}")
c = np.polyfit(np.r_[Q[:5], -Q[:5]], np.r_[up[:5], dn[:5]], 4)
r = [x.real for x in np.roots(np.polyder(c)) if abs(x.imag) < 1e-9 and abs(x.real) < 0.1]
q = min(r, key=abs)
print("best Q by a polynomial through these", q, "L", np.polyval(c, q))
# L over the GeneralizedF near it: T = Q^2 + 2P
for P in (1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1):
    T = q * q + 2 * P
    d = q * np.sqrt(T)
    L = best(LogF([2 / (T + d)], [2 / (T - d)]), R)[0][0]
    print("P", P, "L less the best GeneralizedGamma", L - np.polyval(c, q))
w = (R[0] - R[0].mean()) / R[0].std()
print("slope in P at the Normal, sum of (w^4 - 6 w^2 + 3)/24:", (w**4 - 6 * w**2 + 3).sum() / 24)
