import sys, time, numpy as np, warnings

warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C
import collections

tally = collections.Counter()
worst = -9
T = []
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    r = np.random.default_rng([91, seed])
    n = int(r.integers(8, 80))
    kind = seed % 4
    Z = [
        r.integers(0, 2, n).astype(float),
        r.normal(size=n),
        r.uniform(0, 1, n) * r.integers(0, 2, n),
        r.integers(-1, 2, n).astype(float),
    ][kind]
    x = np.minimum(
        r.weibull(r.uniform(0.6, 4), n) * 5,
        r.exponential(size=n) / (0.01 + 0.1 * np.abs(Z)),
    )
    if seed % 3 == 0:
        x = np.round(x, 1) + 0.1
    cut = np.quantile(x, r.uniform(0.6, 1))
    c = (x > cut).astype(int)
    x = np.minimum(x, cut)
    w = r.integers(1, 4, n) if seed % 5 == 0 else None
    try:
        m = sp.WeibullAH.fit(x, Z[:, None], c=c, n=w)
    except Exception as e:
        tally["fit " + type(e).__name__] += 1
        continue
    a = time.time()
    f = C.check_shapes(m)
    T.append(time.time() - a)
    tally[
        ("proven" if f.gap is not None else f.reason)
        + (" edge" if m.held_at is not None else "")
    ] += 1
    if f.reason in ("higher", "not settled") or f.ranges > 1000:
        print(seed, n, m.maximum, m.held_at, m.params, f)
    if f.gap is None:
        continue
    R = C.rows_of(m)
    L = -m.neg_ll()
    for _ in range(150):
        s = m.params[1] * np.exp(r.normal() * r.choice([0.01, 0.2, 1]))
        p = C.best_at(R, s)
        if p is None:
            continue
        q = p * (1 + r.normal(size=2) * r.choice([0, 1e-6, 1e-3]))
        v = C.log_likelihood(R, s, q[0], q[1:]).lo
        worst = max(worst, v - L - f.gap)
print(
    dict(tally),
    "highest above",
    worst,
    "median %.2f most %.2f s" % (np.median(T), max(T)),
)
