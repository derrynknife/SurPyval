"""Feasibility, in doubles: the dual bound in Q with the fit's multipliers."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

def c(Q):  # log|Q| + h(1/Q^2), by Stirling's series near 0
    Q = np.asarray(Q, float)
    k = 1 / Q**2
    big = k > 50
    exact = np.log(np.abs(Q)) + k * np.log(k) - k - gammaln(k)
    q2 = Q**2
    ser = -0.5 * np.log(2 * np.pi) - q2 / 12 + q2**3 / 360 - q2**5 / 1260 + q2**7 / 1680
    return np.where(big, ser, exact)

def phi2(t):
    return np.where(np.abs(t) < 1e-3, t*t/2 + t**3/6 + t**4/24, np.expm1(t) - t)

def psi(z):  # z + (1-z) log(1-z)
    return np.where(np.abs(z) < 1e-3, z*z/2 + z**3/6 + z**4/12 + z**5/20, z + (1 - z) * np.log1p(-z))

def profile(y, Q):
    """max over rho, a of log rho + mean f_Q(rho y - a); returns value, rho, a."""
    if Q == 0:
        return -0.5*np.log(2*np.pi) - 0.5, 1.0, 0.0
    def neg(p):
        rho, a = np.exp(p[0]), p[1]
        wv = rho * y - a
        return -(np.log(rho) + c(Q) - np.mean(phi2(Q * wv)) / Q**2)
    best = None
    for start in ([0.0, 0.0], [0.0, 0.5], [0.0, -0.5]):
        r = minimize(neg, start, method="BFGS", options={"gtol": 1e-12})
        if best is None or r.fun < best.fun:
            best = r
    return -best.fun, np.exp(best.x[0]), best.x[1]

def multipliers(y, Q, rho, a):
    wv = rho * y - a
    lam = -np.expm1(Q * wv) / Q if Q != 0 else -wv
    lam = lam - lam.mean()  # (feasibility, in doubles for this study)
    return lam

def d(y, Qp, lam):
    T = np.mean(lam * y)
    z = lam * Qp
    if np.any(z >= 1) or T >= 0:
        return np.inf
    return c(Qp) + np.mean(psi(z)) / Qp**2 - np.log(-T) - 1

rng = np.random.default_rng(7)
for n, law in ((200, "LogNormal-ish"), (2000, "slightly skewed")):
    y = rng.normal(size=n) + 0.02 * rng.normal(size=n) ** 2
    y = (y - y.mean()) / y.std()
    Qs = np.linspace(-0.2, 0.2, 81)
    prof = np.array([profile(y, Q)[0] for Q in Qs if Q != 0])
    Qs = Qs[Qs != 0]
    i = int(np.argmax(prof)); Qstar = Qs[i]
    r = minimize(lambda q: -profile(y, q[0])[0], [Qstar], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-15})
    Qstar = r.x[0]; Lstar, rho, a = profile(y, Qstar)
    lam = multipliers(y, Qstar, rho, a)
    print(f"n {n}: Q* {Qstar:.5f}, profile {Lstar:.12f}, bound at Q* - profile {d(y, Qstar, lam) - Lstar:.2e}")
    for dq in (1e-4, 1e-3, 1e-2, 3e-2, 1e-1):
        for s in (-1, 1):
            Q = Qstar + s * dq
            if Q == 0: continue
            print(f"   Q*{'+' if s>0 else '-'}{dq:g}: bound - profile(Q*) {d(y, Q, lam) - Lstar: .3e}   profile(Q) - profile(Q*) {profile(y, Q)[0] - Lstar: .3e}")
