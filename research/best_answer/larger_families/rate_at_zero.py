"""How the best L at a shape nears B as k falls to 0, with running units:
the best L at each shape in 40 digits (Nelder-Mead on the 40-digit
likelihood, u = k z = rho y - a), less B (README, section 2c)."""
import sys; sys.path.insert(0,'.')
import numpy as np, mpmath as mp
from limits import cut_above
from concave import LogGamma, best, mirror
mp.mp.dps = 40
def L_member(k, rho, a, ex, run):
    # u = k z = rho y - a ; z = u/k ; exact: log(beta) + k z - e^z - lgamma(k), beta = rho/k
    k=mp.mpf(k); t=0
    for y in ex:
        u = rho*y - a; z = u/k
        t += mp.log(rho/k) + k*z - mp.exp(z) - mp.loggamma(k)
    for s in run:
        z = (rho*s - a)/k
        t += mp.log(mp.gammainc(k, mp.exp(z), mp.inf, regularized=True))
    return t
def best_at(k, ex, run, start):
    f = lambda r, a: -L_member(k, mp.exp(r), a, ex, run)
    x = mp.matrix(start)
    # a few rounds of coordinate golden search, then Newton-free polish
    import scipy.optimize as so
    g = lambda p: float(f(mp.mpf(p[0]), mp.mpf(p[1])))
    r = so.minimize(g, [float(start[0]), float(start[1])], method='Nelder-Mead', options=dict(xatol=1e-12, fatol=1e-14, maxiter=4000))
    return -r.fun, r.x
cases = {
 'cut at an exact failure': ([0.0, 0.4, 0.9, 1.0], [0.2, 0.5]),
 'cut between rows (running unit nearest)': ([0.0, 0.3, 0.6], [0.2, 0.55, 0.62]),
}
for name,(ex,run) in cases.items():
    y=(np.r_[ex,run], np.r_[ex,[np.inf]*len(run)], np.ones(len(ex)+len(run)))
    Bc, m, r = cut_above(y)
    print(name, 'B (cut above)', Bc, 'm', m, 'rate', r)
    start=[np.log(r), r*m]
    for k in (0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002):
        v, p = best_at(k, ex, run, start); start = p
        print('   k %.3f  Lam - B = %.3e   k log(1/k) = %.3e' % (k, v - Bc, k*np.log(1/k)))
