"""With windows, L can have no upper limit although no one age explains every
row: a failure at the end of its own window. Log ages; GeneralizedGamma with
Q < 0, k = r b, on its way to a Pareto law that starts at m."""
import mpmath as mp

mp.mp.dps = 60


def L(b, m=mp.mpf("0.5"), r=1):
    k = r * b
    g = lambda y: mp.exp(-(y - m) / b)
    lf = lambda y: -mp.log(b) - mp.loggamma(k) + k * mp.log(g(y)) - g(y)
    F0 = mp.gammainc(k, g(0), mp.inf, regularized=True)
    return lf(0) - mp.log(F0) + lf(mp.log(3)) + lf(mp.log(5))


print("failed at 1 (tr = 1), at 3 and at 5 (no windows)")
for b in ("0.5", "0.2", "0.1", "0.05", "0.02", "0.01"):
    print("  b", b, " L", mp.nstr(L(mp.mpf(b)), 8))
