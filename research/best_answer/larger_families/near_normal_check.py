"""The near-Normal bound in Q with the Normal's multipliers, against the
profile in 30 digits (near_normal_q.md)."""
import numpy as np, mpmath as mp
from scipy.optimize import minimize
mp.mp.dps = 30
rng = np.random.default_rng(5)
y = np.log(rng.weibull(1.5, 40)); y = (y - y.mean()) / y.std()
N = len(y)

def c(Q):  # log|Q| + h(1/Q^2), h(k) = k log k - k - lgG(k)
    Q = mp.mpf(Q); k = 1 / Q**2
    return mp.log(abs(Q)) + k * mp.log(k) - k - mp.loggamma(k)

def psi(z):
    z = mp.mpf(z)
    return z + (1 - z) * mp.log(1 - z)

def d(Q):  # the bound a unit, Normal multipliers (infinite where some -Q y >= 1)
    if Q == 0: return -0.5 * mp.log(2 * mp.pi) - 0.5
    if any(-Q * yi >= 1 for yi in y): return mp.inf
    return c(Q) - 1 + mp.fsum(psi(-Q * yi) for yi in y) / N / mp.mpf(Q)**2

def f(Q, w):  # the log density of w for shape Q, a unit
    Q = mp.mpf(Q); k = 1 / Q**2
    t = Q * w
    return c(Q) - k * (mp.exp(t) - 1 - t)

def Lam(Q):  # profile a unit over rho, a, in 30 digits by Newton from a scipy start
    if Q == 0: return -0.5 * np.log(2 * np.pi) - 0.5
    g = lambda p: -float(np.log(p[0]) + np.mean([float(f(Q, p[0] * yi - p[1])) for yi in y]))
    r = minimize(g, [1.0, 0.0], method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-15, "maxiter": 4000})
    rho, a = mp.mpf(r.x[0]), mp.mpf(r.x[1])
    F = lambda rho, a: mp.log(rho) + mp.fsum(f(Q, rho * yi - a) for yi in y) / N
    for _ in range(8):  # Newton in 30 digits
        g1 = [mp.diff(lambda r_: F(r_, a), rho), mp.diff(lambda a_: F(rho, a_), a)]
        H = mp.matrix([[mp.diff(lambda r_: F(r_, a), rho, 2), mp.diff(lambda r_, a_: F(r_, a_), (rho, a), (1, 1))],
                       [mp.diff(lambda r_, a_: F(r_, a_), (rho, a), (1, 1)), mp.diff(lambda a_: F(rho, a_), a, 2)]])
        step = mp.lu_solve(H, mp.matrix(g1))
        rho, a = rho - step[0], a - step[1]
    return F(rho, a)

skew = float(np.mean(y**3))
print("slope of the bound at 0 (numerical):", float((d(1e-6) - d(-1e-6)) / 2e-6), " -skewness/6:", -skew / 6)
for Q in (-0.3, -0.1, -0.03, -0.01, 0.0, 0.01, 0.03, 0.1, 0.3):
    L = Lam(Q); D = d(Q)
    print(f"Q {Q:6}: bound {float(D): .12f}  profile {float(L): .12f}  bound - profile {float(D - L): .3e}")
