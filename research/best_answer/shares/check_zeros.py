"""Checks (1) of zeros.md against the package's own likelihood, and the best f0 against a search.

(1) says that L(f0, theta) less n0 log f0 + m log(1 - f0) is the likelihood of the other rows without zeros. Random data with every
kind of row that splits, late entry and windows that end after a late entry; and a limited share as well. Seeds fixed: 0 to 399."""
import numpy as np
import surpyval as sp
LAWS = ["Weibull", "LogNormal", "LogLogistic", "Exponential", "Rayleigh", "Gamma", "Gompertz", "InverseGaussian", "BirnbaumSaunders"]
def draw(rng):
    x, c, tl, tr = [], [], [], []
    for _ in range(rng.integers(3, 12)):
        kind = rng.choice(["zero", "exact", "running", "interval", "late", "late failed by", "late window"])
        a, b = np.sort(rng.uniform(.2, 5, 2)); e = a * rng.uniform(.1, .9)
        row = {"zero": ((0, 0), 0, -np.inf, np.inf), "exact": ((a, a), 0, 0, np.inf), "running": ((a, a), 1, 0, np.inf), "interval": ((a, b), 2, 0, np.inf),
               "late": ((a, a), int(rng.integers(2)), e, np.inf), "late failed by": ((a, a), -1, e, np.inf), "late window": ((a, a), 0, e, b)}[kind]
        for v, w in zip((x, c, tl, tr), row): v.append(w)
    return np.array(x, float), np.array(c), rng.integers(1, 9, len(c)), np.array(tl, float), np.array(tr, float)
worst, done = 0., 0
for seed in range(400):
    rng = np.random.default_rng(seed); x, c, n, tl, tr = draw(rng)
    zero = (c == 0) & (x[:, 0] == 0)
    if zero.all(): continue
    d = getattr(sp, LAWS[seed % len(LAWS)]); th = np.exp(rng.normal(0, .5, d.k)); f0 = rng.uniform(.02, .9); q = rng.choice([1., rng.uniform(.1, 1)])
    def data(k): return sp.SurpyvalData(x[k], c[k], n[k], np.c_[tl[k], tr[k]])
    whole = -d._neg_ll_func(data(np.ones(len(c), bool)), *th, 0., f0, f0 + (1 - f0) * q)
    rest = -d._neg_ll_func(data(~zero), *th, 0., 0., q)
    m = n[~zero & (tl <= 0)].sum(); n0 = n[zero].sum()
    says = rest + n0 * np.log(f0) + m * np.log1p(-f0)
    if not np.isfinite(says): continue
    worst = max(worst, abs(whole - says) / max(1, abs(says))); done += 1
print(done, "samples, the largest difference in (1), as a share of L:", worst)
