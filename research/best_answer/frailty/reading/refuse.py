import numpy as np, warnings, surpyval as sp
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter
from surpyval.univariate.regression.frailty import _variance_proof as V

np.seterr(all="ignore")
warnings.simplefilter("ignore")
src = open("read_other.py").read().split("seed,count=")[0]
exec(src)
x = np.array([5, 5, 3, 9, 9, 9, 2, 4.0])
g = np.array([0, 0, 0, 1, 1, 1, 2, 2])
d = np.array([1, 1, 0, 1, 1, 1, 0, 0])
for fam in ("gamma", "lognormal", "positive_stable", "inverse_gaussian"):
    try:
        m = FrailtyFitter.create(sp.Weibull, fam).fit(x, groups=g, c=1 - d)
        print(fam, "fitted", m.maximum)
    except Exception as e:
        print(fam, type(e).__name__)
D = np.array([2, 3, 0])
for b in (
    5,
    20,
    80,
    320,
    1280,
):  # own likelihood, log space, theta=b (gamma), alpha=1; and lognormal sd=b
    from scipy.special import gammaln

    lx = np.log(x)
    G = 0.0
    for k in range(3):
        on = g == k
        lH = np.logaddexp.reduce(b * lx[on])
        t = float(b)
        G += np.sum(np.log1p(t * np.arange(D[k]))) - (
            D[k] + 1 / t
        ) * np.logaddexp(0, np.log(t) + lH)
    ev = np.sum(d * (np.log(b) + (b - 1) * lx))
    print(b, "gamma", round(ev + G, 2))
# one failure earlier than its group's last age: not refused
d2 = d.copy()
d2[2] = 1
print("not all last:", V.tied_at_the_end(x, d2 == 1, np.ones(8), g))
for n in (np.full(8, 0.5), np.array([0.5] * 4 + [1.0] * 4)):
    try:
        m = sp.CoxFrailty.fit([1, 2, 3, 4, 5, 6, 7, 8.0], groups=g, n=n)
        print("fractional n", m.maximum, m.maximum_gap, m.log_likelihood)
    except Exception as e:
        print("fractional n", type(e).__name__, str(e)[:100])
