import sys, time, collections, numpy as np, warnings

warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.univariate.regression import AdditiveHazardsFitter
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C

G = AdditiveHazardsFitter.create(sp.Gompertz)
t = collections.Counter()
T = []
worst = -9
bound = 0
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    r = np.random.default_rng([96, seed])
    p = int(sys.argv[3])
    n = int(r.integers(10, 80))
    Z = [
        r.normal(size=(n, p)),
        r.integers(0, 2, (n, p)).astype(float),
        np.eye(p + 1)[r.integers(0, p + 1, n)][:, 1:],
    ][seed % 3]
    g = r.choice([-0.3, 0.05, 0.4, 1.5])
    u = r.exponential(size=n)
    q = 1 + g * u / r.uniform(0.02, 0.4)
    b = np.where(q > 0, np.log(np.maximum(q, 1e-9)) / g, 30.0)
    x = (
        np.minimum(
            np.minimum(b, 30.0),
            r.exponential(size=n) / (0.01 + 0.1 * np.abs(Z).sum(1)),
        )
        + 0.01
    )
    cut = np.quantile(x, r.uniform(0.6, 1))
    c = (
        (x >= max(cut, 1e-9)).astype(int)
        if cut < x.max()
        else (x >= 30).astype(int)
    )
    x = np.minimum(x, cut)
    try:
        m = G.fit(x, Z, c=c)
    except Exception as e:
        t[type(e).__name__] += 1
        continue
    a = time.time()
    f = C.check_shapes(m)
    T.append(time.time() - a)
    t[("proven" if f.gap is not None else f.reason)] += 1
    if f.reason in (
        "higher",
        "not settled",
        "out of steps",
    ) or f.reason.startswith("no ceil"):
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
    R = C.rows_of(m)
    if isinstance(R, str):
        print(R)
        continue
    L = -m.neg_ll()
    X = R.x.max()
    late, e1, e2 = (
        C.late_balances(R),
        C.early_balances(R),
        C.early_balances(R, last=False),
    )
    for _ in range(40):
        s = m.params[0] * X * np.exp(
            r.normal() * r.choice([0.01, 0.2, 1])
        ) + r.choice([0, r.normal() * 5])
        M = R._replace(law=C.RISING if s >= 0 else C.FALLING)
        q = C.best_at(M, abs(s))
        if q is None:
            continue
        v = C.log_likelihood(M, abs(s), q[0], q[1:]).lo
        if f.gap is not None:
            worst = max(worst, v - L - f.gap)
        if late and e1:
            for S0 in (abs(s), abs(s) * 0.8):
                b = (
                    C.gompertz_up(M, S0, late[0], e1)
                    if s >= 0
                    else C.gompertz_down(M, S0, late[0], e2)
                )
                bound += np.isfinite(b)
                assert v <= b, (seed, s, v, b)
print(
    sys.argv[3],
    dict(t),
    worst,
    "ends checked",
    bound,
    "median %.2f most %.2f" % (np.median(T), max(T)),
)
