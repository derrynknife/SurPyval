"""How flat the ridge is (limited.md, section 6): one age T at which the running units were last seen.

A failure's age, given that it failed by T, has u = (x/T)^b in (0, 1) with density l e^(-l u) / (1 - e^(-l)), l = -log S0(T) for a Weibull. The log-likelihood
falls, per failure and on average, by KL(l, l') when l is moved to l' and the shape to its best. The share goes along: p F0(T) stays the share that failed.
Numbers by quadrature on 4,000 points in log u."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import norm
t, w = np.polynomial.legendre.leggauss(4000); s = 20 * (t - 1); ws = 20 * w                       # s = log u in (-40, 0)
u = np.exp(s)
def dens(l): return (l / -np.expm1(-l) if l > 1e-12 else 1.) * np.exp(-l * u) * u * ws           # masses of u
def curve(l):
    """Information on l with the shape free."""
    m = dens(l); a = u - m @ u; b = 1 + s - l * u * s; b = b - m @ b
    return m @ a**2 - (m @ (a * b))**2 / (m @ b**2)
def weibull(F, F2):
    """KL from S0(T) = 1 - F to 1 - F2, the shape at its best."""
    l, l2 = -np.log1p(-F), -np.log1p(-F2) if F2 < 1 else np.inf; m = dens(l); lp = lambda k, sh: np.log(k / -np.expm1(-k)) + np.log(sh) + (sh - 1) * s - k * np.exp(sh * s)
    own = m @ lp(l, 1.); return minimize_scalar(lambda v: own - m @ lp(l2, np.exp(v)), bounds=(-3, 3), method="bounded", options=dict(xatol=1e-10)).fun
def lognormal(F, F2):
    """The same for a LogNormal: z = a + b y with z(T) fixed by F."""
    z0, z2 = norm.ppf(F), norm.ppf(F2); g = z0 - np.linspace(0, 12 + abs(z0), 20001)[::-1]; m = norm.pdf(g); m /= m.sum()
    own = m @ norm.logpdf(g) - norm.logcdf(z0); f = lambda v: own - (m @ norm.logpdf(z2 + np.exp(v) * (g - z0)) + v - norm.logcdf(z2))
    return minimize_scalar(f, bounds=(-4, 4), method="bounded", options=dict(xatol=1e-10)).fun
if __name__ == "__main__":
    print("information on l per failure: l -> 0: %.6f (1/48 = %.6f)" % (curve(1e-9), 1 / 48))
    for l in (.5, 1, 2, 3, 5, 8): print("  l = %g  F0(T) = %.3f  information %.5f" % (l, -np.expm1(-l), curve(l)))
    print("failures needed before p = 1 is 1.92 below the best (a 95% interval for p ends below 1); true share p, F0(T)")
    print("  F0(T)      " + "".join("%16s" % ("p = %g" % p) for p in (.9, .5, .2, .05)))
    for F in (.3, .5, .7, .9, .95, .99):
        print("  %.2f Weibull  " % F + "".join("%16.0f" % (1.92 / weibull(F, p * F)) for p in (.9, .5, .2, .05)))
        print("  %.2f LogNormal" % F + "".join("%16.0f" % (1.92 / lognormal(F, p * F)) for p in (.9, .5, .2, .05)))
