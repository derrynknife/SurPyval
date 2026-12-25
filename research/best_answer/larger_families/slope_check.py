"""Two formulas of the README against finite differences: the slope of log f
into the GeneralizedF at a GeneralizedGamma, and the GeneralizedF's change
near a law with two tails (zeta(2) s1 s2)."""
import mpmath as mp

mp.mp.dps = 40
k, G = mp.mpf("1.7"), mp.mpf("0.9")
lf = lambda e: mp.loggamma(k + 1 / e) - mp.loggamma(k) - mp.loggamma(1 / e) + k * mp.log(G * e) - (k + 1 / e) * mp.log1p(G * e)
l0 = k * mp.log(G) - G - mp.loggamma(k)
e = mp.mpf("1e-12")
print("slope", mp.nstr((lf(e) - l0) / e, 10), "formula", mp.nstr(((G - k) ** 2 - k) / 2, 10))
a, b, h = mp.mpf("1.3"), mp.mpf("0.4"), mp.mpf("1e-6")
c = 1 / (h * mp.beta(a * h, b * h)) / (a * b / (a + b)) - 1
print("two tails: density times 1 +", mp.nstr(c / h**2, 8), "b^2, formula", mp.nstr(mp.zeta(2) * a * b, 8))
