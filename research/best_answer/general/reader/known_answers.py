"""Known answers. Never 'proven' where it is not so."""

import sys

sys.path.insert(0, ".")
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from surpyval.utils import box_proof as bp, enclosures as en

np.seterr(all="ignore")


def show(name, f):
    print(
        f"{name}: {f.status} gap={f.gap} exists={f.exists} only_one={f.only_one} boxes={f.search.boxes if f.search else None}",
        flush=True,
    )


# 1. A pole: 1/p over [-1,1], unbounded above
for lv in (3.0, 5.0, 50.0):
    print(
        "pole 1/p, level",
        lv,
        bp.nowhere_above(lambda p: p[0].inverse(), [-1], [1], lv).status,
    )
# 2. Generalised Pareto, failures and censored rows, (log s, xi)
rng = np.random.default_rng(21)
worst = 0
for k in range(12):
    xi = [-0.45, -0.3, 0.2][k % 3]
    n = 8
    y = ((1 - rng.uniform(size=n)) ** -xi - 1) / xi
    c = np.quantile(y, 0.6)
    x = np.minimum(y, c)
    d = (y < c) * 1.0

    def t(p, x=x, d=d):
        z = en.exp(-p[0]) * x
        w = z * p[1]
        return -p[0] * d - en.log1p(w) * d - z * en.log1p_ratio(w)

    def L(q):
        z = x * np.exp(-q[0])
        w = z * q[1]
        if np.min(1 + w) <= 0:
            return -1e300
        return np.sum(d * (-q[0] - np.log1p(w)) - np.log1p(w) / q[1])

    lo, hi = [-3.0, -0.9], [3.0, 3.0]
    G = [
        (a, b)
        for a in np.linspace(-3, 3, 241)
        for b in np.linspace(-0.9, 3, 157)
    ]
    v = np.array([L(g) for g in G])
    i = np.argmax(v)
    r = minimize(
        lambda q: (
            -L(q) if lo[1] <= q[1] <= hi[1] and abs(q[0]) <= 3 else 1e300
        ),
        G[i],
        method="Nelder-Mead",
        options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000),
    )
    top = -r.fun
    f = bp.nowhere_above(t, lo, hi, top - 0.05, boxes=30000)
    g = bp.prove_maximum(
        t, bp.climb(t, r.x, lo, hi), lo, hi, -np.inf, boxes=30000
    )
    print(
        "GPD",
        k,
        "level top-0.05:",
        f.status,
        "(must not be proven) | at the top:",
        g.status,
        g.gap,
        "at",
        np.round(r.x, 3),
    )
# 3. two peaks (Cauchy location), lower peak, and a little off the top
x = np.array([-5.0, -4.6, 4.0, 5.0, 5.5])


def ca(p):
    return -en.log(1.0 + (x - p[0]).square())


Lc = lambda m: -np.sum(np.log(1 + (x - m) ** 2))
hi_ = bp.climb(ca, [4.9])
lo_ = bp.climb(ca, [-4.8])
print("peaks", hi_, Lc(hi_), lo_, Lc(lo_))
out = -5 * np.log(1 + 20.0**2) + 1
for nm, a in (
    ("top", hi_),
    ("lower peak", lo_),
    ("off 1e-3", hi_ + 1e-3),
    ("off 1e-4", hi_ + 1e-4),
    ("off 3e-2", hi_ + 3e-2),
):
    f = bp.prove_maximum(ca, a, [-30], [30], out)
    show("Cauchy " + nm, f)
    print("    true shortfall", Lc(hi_) - Lc(a))
# ties: two equal peaks
xs = np.array([-4.0, 4.0])
tie = lambda p: -en.log(1.0 + (xs - p[0]).square())
show(
    "Cauchy tie",
    bp.prove_maximum(tie, bp.climb(tie, [3.8]), [-30], [30], -13.0),
)
# 4. no maximum
xx = np.array([1.0, 2.0, 4.0, 7.0])


def wo(p):  # Weibull with an offset: log a, log b, g
    gap = xx - p[2]
    lg = en.log(gap) - p[0]
    b = en.exp(p[1])
    return p[1] - p[0] + (b - 1.0) * lg - en.exp(b * lg)


show(
    "3-par Weibull, unbounded",
    bp.prove_maximum(
        wo,
        bp.climb(wo, [1.3, 0.3, 0.3]),
        [-3, -3, -20],
        [5, 3, 2.0],
        -np.inf,
        boxes=40000,
    ),
)


def mix(p):  # two normals, one spread to 0
    a = -0.5 * ((xx - p[0]) * en.exp(-p[1])).square() - p[1]
    b = (
        -0.5 * ((xx - 3.5) / 2.0).square()
        if False
        else en.constant(-0.5 * ((xx - 3.5) / 2.0) ** 2 - np.log(2.0))
    )
    return en.logaddexp(a, b)


show(
    "normal mixture, spread to 0",
    bp.prove_maximum(
        mix, [3.5, 0.8], [-5, -40], [12, 4], -np.inf, boxes=40000
    ),
)
one = np.array([3.0])
wb = lambda p: (
    p[1]
    + (en.exp(p[1]) * (en.log(en.constant(one)) - p[0]))
    - en.log(en.constant(one))
) - en.exp(en.exp(p[1]) * (en.log(en.constant(one)) - p[0]))
for b in (2.0, 20.0):
    show(
        f"Weibull one age, log b to {b}",
        bp.prove_maximum(
            wb, [np.log(3.0), 1.0], [-2, -3], [4, b], np.inf, boxes=40000
        ),
    )
c = np.array([1.0, 2.0])
show(
    "all censored",
    bp.prove_maximum(lambda p: -en.exp(p[0]) * c, [-9.0], [-20], [3], 0.0),
)
# 5. random mixtures, any start
bad = 0
cnt = {}
for s in range(120):
    r = np.random.default_rng([31, s])
    m = r.uniform(-6, 6, 3)
    w = r.uniform(0.3, 3, 3)
    h = r.normal(size=3) * 0.4

    def b(p, m=m, w=w, h=h):
        return en.log(
            sum(
                (
                    en.exp(h[i] - (p[0] - m[i]).square() * w[i])
                    for i in range(1, 3)
                ),
                en.exp(h[0] - (p[0] - m[0]).square() * w[0]),
            )
            + 1e-9
        )

    g = np.linspace(-9, 9, 180001)
    V = np.log(
        sum(np.exp(h[i] - (g - m[i]) ** 2 * w[i]) for i in range(3)) + 1e-9
    )
    a = bp.climb(b, [r.uniform(-6, 6)]) + r.choice([0, 1e-5, 1e-3, 1e-1])
    va = float(np.interp(a[0], g, V))
    f = bp.prove_maximum(b, a, [-9], [9], -np.inf, boxes=20000)
    true = V.max() - np.log(
        sum(np.exp(h[i] - (a[0] - m[i]) ** 2 * w[i]) for i in range(3)) + 1e-9
    )
    cnt[f.status] = cnt.get(f.status, 0) + 1
    if (
        f.status == "proven"
        and true > 1e-6 + 1e-12
        or f.status == "higher"
        and true < 0.9e-6 - 1e-8
    ):
        bad += 1
        print("BAD", s, true, f.status)
print("random mixtures", cnt, "wrong", bad)
