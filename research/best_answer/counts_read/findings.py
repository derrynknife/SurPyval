"""The cases found on reading the proofs for counts and discrete lives
(Discretize, NegativeBinomial, BetaGeometric, two-stage Hypoexponential).
Run it on the branch under review. Truths are from mpmath, 40 digits."""

import warnings

import mpmath as mp
import numpy as np

import surpyval as sp

warnings.simplefilter("ignore")
mp.mp.dps = 40


def weibull(x, a, b):
    return -mp.expm1(-((mp.mpf(x) / mp.mpf(a)) ** mp.mpf(b))) if x else 0


def true_ll(x, a, b):
    return mp.fsum(
        mp.log(weibull(int(k), a, b) - weibull(int(k) - 1, a, b)) for k in x
    )


def as_intervals(x):
    x = np.asarray(x, dtype=float)
    return np.column_stack([x - 1, x]), np.full(len(x), 2)


print("1. Discretize(Weibull): said to be proven, and short of the maximum")
x = [3625, 3935, 5198, 4058, 4635, 4749, 4042, 4841, 4004, 3275, 19, 30]
held = {"fixed": {"beta": 5.9}}
d = sp.Discretize(sp.Weibull).fit(x, **held)
i = sp.Weibull.fit(*as_intervals(x), **held)
at, best = (true_ll(x, *m.params) for m in (d, i))
print("  ", d.maximum, "gap", d.maximum_gap, "alpha", d.params[0])
print("   as intervals: alpha", i.params[0], i.maximum)
print("   truly short by", mp.nstr(best - at, 4), end="; ")
print("log-likelihood off by", mp.nstr(-mp.mpf(float(d.neg_ll())) - at, 4))

print("2. Discretize not verified, and far off, where the intervals are")
rng = np.random.default_rng(4242)
x = [3, 100, *rng.integers(95, 106, 60).tolist()]
d = sp.Discretize(sp.Weibull).fit(x)
i = sp.Weibull.fit(*as_intervals(x))
print("  ", d.params, d.maximum, "| intervals", i.params, i.maximum)
print("   short by", mp.nstr(true_ll(x, *i.params) - true_ll(x, *d.params), 4))

print("3. zeros and a limited share: refused before, now a nan")
for F in (sp.Exponential, sp.Rayleigh):
    m = sp.Discretize(F).fit([0, 0, 0, 0, 7, 7], lfp=True, zi=True)
    print("  ", m.dist.name, m.params, m.maximum, "neg_ll", m.neg_ll())

print("4. NegativeBinomial: one maximum, any censoring, not proven")
for last in (8, 30, 62):
    m = sp.NegativeBinomial.fit([1, 1, last], [1, 0, 0], [3, 3, 1])
    print("  ", last, m.params, m.maximum)

print("5. Hypoexponential: rates far apart, not proven")
g = np.array([0.05, 0.3, 1.0, 2.0])
for ratio in (300, 3000):
    e = 1 / ratio
    S = np.append(1, (np.exp(-g) - e * np.exp(-g / e)) / (1 - e))
    n = np.round(1e4 * np.append(-np.diff(S), S[-1])).astype(int)
    low = np.append(0, g)
    ends = np.column_stack([low, np.append(low[1:], 2.0)])
    m = sp.Hypoexponential.fit(ends, [2, 2, 2, 2, 1], n, stages=2)
    print("  ", ratio, m.params, m.maximum)

print("6. A likelihood that does not change with beta, refused as rising")
for D, c in ((sp.Discretize(sp.Weibull), 0), (sp.Weibull, -1)):
    try:
        D.fit([1, 1, 1], [c] * 3, fixed={"alpha": 1.0})
    except ValueError as error:
        print("  ", D.name, str(error)[:110])
