import sys, time, json, warnings, numpy as np, surpyval as sp
from surpyval.univariate.regression.frailty.frailty_fitter import FrailtyFitter

warnings.simplefilter("ignore")
np.seterr(all="ignore")
out = []


def run(tag, f):
    t = time.perf_counter()
    try:
        m = f()
        ll = (
            -m._neg_ll
            if getattr(m, "_neg_ll", None) is not None
            else m.log_likelihood
        )
        r = [tag, m.maximum, float(ll), float(m.theta)]
    except Exception as e:
        r = [tag, type(e).__name__, str(e)[:70], None]
    out.append(r + [time.perf_counter() - t])


for i in range(36):
    rng = np.random.default_rng([77, i])
    G = int(rng.integers(3, 12))
    m = int(rng.integers(1, 7))
    g = np.repeat(np.arange(G), m)
    w = rng.gamma(1, 1, G)
    x = (rng.exponential(size=g.size) / w[g]) ** 0.7 * [10, 1e-9, 1e9][i % 3]
    d = (rng.random(g.size) < 0.7) * 1
    Z = rng.normal(size=(g.size, 1))
    if d.sum() < 3:
        continue
    if i % 4 == 3:
        Z = np.column_stack(
            [Z, Z[:, 0] * (1 + 1e-7 * rng.normal(size=g.size))]
        )
    if i % 6 == 5:
        x = np.where(
            d == 1, 20.0 * [1, 1e-9, 1e9][i % 3], x
        )  # failures tied at one age
    for name in ("Weibull", "Exponential"):
        for fam in (
            "gamma",
            "lognormal",
            "inverse_gaussian",
            "positive_stable",
        ):
            if fam != "gamma" and i % 3:
                continue
            run(
                f"{i} {name} {fam}",
                lambda: FrailtyFitter.create(getattr(sp, name), fam).fit(
                    x, Z=Z, groups=g, c=1 - d
                ),
            )
    for fam in ("gamma", "lognormal", "inverse_gaussian", "positive_stable"):
        if fam != "gamma" and i % 3:
            continue
        run(
            f"{i} Cox {fam}",
            lambda: sp.CoxFrailty.fit(x, Z=Z, groups=g, c=1 - d, family=fam),
        )
json.dump(out, open(sys.argv[1], "w"))
