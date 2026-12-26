"""The late-entry ceiling on random fits: python check_late_entry.py FIRST LAST W|G.
Each fit is asked for, 40 members near it are held against the ceiling, against
the bounds of the ends, and against the value the package gives them."""

import sys, time, collections, numpy as np, warnings

warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.univariate.regression import AdditiveHazardsFitter
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C

kind = sys.argv[3]
G = sp.WeibullAH if kind == "W" else AdditiveHazardsFitter.create(sp.Gompertz)
t = collections.Counter()
T = [0]
worst = -9
bound = 0
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    r = np.random.default_rng([102, seed])
    p = 1 + seed % 2
    n = int(r.integers(12, 80))
    Z = (
        r.normal(size=(n, p))
        if seed % 4 < 2
        else r.integers(0, 2, (n, p)).astype(float)
    )
    x = (
        np.minimum(
            5 * r.weibull(r.uniform(0.6, 4), n),
            r.exponential(size=n) / (0.01 + 0.1 * np.abs(Z).sum(1)),
        )
        + 0.02
    )
    e = x * r.uniform(0, 0.95, n)
    mix = seed % 3
    if mix == 0:
        e = e * (r.random(n) < 0.5)
    cut = np.quantile(x, r.uniform(0.6, 1))
    c = (x > cut).astype(int)
    x = np.minimum(x, cut)
    ok = e < x
    x, e, c, Z = x[ok], e[ok], c[ok], Z[ok]
    n = x.size
    try:
        m = G.fit(x, Z, c=c, tl=np.where(e > 0, e, -np.inf))
    except Exception as E:
        t[type(E).__name__] += 1
        continue
    a = time.time()
    f = C.check_shapes(m)
    T.append(time.time() - a)
    t[
        (
            ["some", "all", "all"][mix],
            "proven" if f.gap is not None else f.reason,
        )
    ] += 1
    if f.reason in (
        "higher",
        "not settled",
        "out of steps",
    ) or f.reason.startswith("no ceil"):
        print(
            kind,
            seed,
            n,
            mix,
            m.maximum,
            m.held_at,
            m.params,
            m.neg_ll(),
            f,
            round(T[-1], 1),
            flush=True,
        )
    R = C.rows_of(m)
    if isinstance(R, str):
        continue
    L = -m.neg_ll()
    X = R.x.max()
    late, e1, e2 = (
        C.late_balances(R),
        C.early_balances(R),
        C.early_balances(R, last=False),
    )
    for _ in range(40):
        if kind == "W":
            s = m.params[1] * np.exp(r.normal() * r.choice([0.01, 0.2, 1.5]))
            M = R._replace(law=C.NEXT) if s < 1 and np.all(R.e > 0) else R
        else:
            s = m.params[0] * X * np.exp(
                r.normal() * r.choice([0.01, 0.2, 1])
            ) + r.choice([0, r.normal() * 5])
            M = R._replace(law=C.RISING if s >= 0 else C.FALLING)
        q = C.best_at(M, abs(s))
        if q is None:
            t["none"] += 1
            continue
        v = C.log_likelihood(M, abs(s), q[0], q[1:]).lo
        # the package's own value of the same member
        if kind == "W":
            tt = q[0] / (s if M.law is C.NEXT else 1)
            P = [X * tt ** (-1 / s), s, *q[1:]]
        else:
            tt = q[0] * (np.exp(-s * R.e.min() / X) if s < 0 else 1)
            g = s / X
            P = [g, tt * g / np.expm1(s), *q[1:]]
        if np.isfinite(v):
            own = -float(m.model.neg_ll(m.data, *P))
            if not abs(own - v) < 1e-6 * (1 + abs(v)):
                t["VALUE"] += 1
                print("value", seed, s, own, v)
        if f.gap is not None:
            worst = max(worst, v - L - f.gap)
        if late and e1:
            for S0 in (abs(s), abs(s) * 0.8):
                b = (
                    C.far_up(M._replace(law=C.WEIBULL), S0, late[0], e1)
                    if kind == "W"
                    else (
                        C.gompertz_up(M, S0, late[0], e1)
                        if s >= 0
                        else min(
                            C.late_down(M, S0, h, e2)
                            for h in [late[0], *e2[:4]]
                        )
                    )
                )
                bound += np.isfinite(b)
                assert v <= b, (seed, s, v, b)
print(
    kind,
    dict(t),
    "above",
    worst,
    "ends",
    bound,
    "median %.2f most %.2f" % (np.median(T), max(T)),
)
