import sys, time, collections, numpy as np, warnings

warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C

t = collections.Counter()
T = []
worst = -9
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    r = np.random.default_rng([94, seed])
    p = int(sys.argv[3])
    n = int(r.integers(15, 90))
    Z = [
        r.normal(size=(n, p)),
        r.integers(0, 2, (n, p)).astype(float),
        np.eye(p + 1)[r.integers(0, p + 1, n)][:, 1:],
    ][seed % 3]
    x = np.minimum(
        r.weibull(r.uniform(0.6, 4), n) * 5,
        r.exponential(size=n) / (0.01 + 0.1 * np.abs(Z).sum(1)),
    )
    cut = np.quantile(x, r.uniform(0.6, 1))
    c = (x > cut).astype(int)
    x = np.minimum(x, cut)
    try:
        m = sp.WeibullAH.fit(x, Z, c=c)
    except Exception as e:
        t[type(e).__name__] += 1
        continue
    a = time.time()
    f = C.check_shapes(m)
    T.append(time.time() - a)
    t["proven" if f.gap is not None else f.reason] += 1
    if f.reason in ("higher", "not settled", "out of steps") or T[-1] > 20:
        print(
            seed,
            n,
            m.maximum,
            m.held_at,
            m.params,
            f,
            round(T[-1], 1),
            flush=True,
        )
    if f.gap is None:
        continue
    R = C.rows_of(m)
    L = -m.neg_ll()
    for _ in range(60):
        s = m.params[1] * np.exp(r.normal() * r.choice([0.01, 0.2, 1]))
        q = C.best_at(R, s)
        if q is None:
            continue
        worst = max(worst, C.log_likelihood(R, s, q[0], q[1:]).lo - L - f.gap)
print(
    sys.argv[3],
    dict(t),
    worst,
    "median %.2f most %.2f" % (np.median(T), max(T)),
)
