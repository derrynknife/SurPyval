"""The functions of distributions/_stable.py before and after small ratios
go through the logs: bit for bit the same above the limit, and joined
without a step at it.

    git show f87605c0c:surpyval/univariate/parametric/distributions/_stable.py > old.py
    python research/best_answer/small_ratios.py old.py
"""

import importlib.util, sys, warnings
import autograd.numpy as anp
import numpy as np
from autograd import elementwise_grad, grad, hessian
import surpyval.univariate.parametric.distributions._stable as new
import surpyval as sp

warnings.simplefilter("ignore")
spec = importlib.util.spec_from_file_location("old_stable", sys.argv[1])
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
rng = np.random.default_rng(0)
bits = lambda v: (np.asarray(v).dtype, np.shape(v), np.asarray(v).tobytes())
checked = 0


def same(what, f, g):
    global checked

    def run(q):
        try:
            return bits(q())
        except Exception as e:
            return type(e).__name__

    a, b = run(f), run(g)
    checked += 1
    assert a == b, what


# 1. ratio_power and log_ratio, above the limit, with 0, inf, nan and below 0
LIMIT = new._SMALL_RATIO
scales = [
    1.0,
    3,
    0.37,
    1e5,
    7e-9,
    1e79,
    1e149,
    1e-149,
    1e160,
    1e-170,
    np.float64(12.5),
]
powers = [0.05, 1, 2, -0.95, 3.7, 0.0, np.float64(1.3)]
for s in scales:
    r = np.exp(rng.uniform(np.log(LIMIT) + 0.01, 200, 400))
    with np.errstate(all="ignore"):
        x = r * float(s)
    x = x[x / float(s) > LIMIT]
    ends = np.array([0.0, np.inf, np.nan, -1.0])
    sets = [
        x,
        np.append(x, 0.0),
        np.append(x, ends),
        ends,
        np.array([]),
        x.reshape(-1, 1) if x.size else x,
    ]
    sets += (
        [np.arange(0, 9), np.arange(1, 9)]
        + [float(v) for v in x[:20]]
        + [0.0, np.inf, np.nan, 1, 0, 5]
    )
    sets = [
        v
        for v in sets
        if not np.any((np.asarray(v) > 0) & (np.asarray(v) / float(s) < LIMIT))
    ]
    for v in sets:
        same(
            ("log_ratio", s, v),
            lambda: old.log_ratio(v, s),
            lambda: new.log_ratio(v, s),
        )
        for p in powers:
            same(
                ("ratio_power", s, p, v),
                lambda: old.ratio_power(v, s, p),
                lambda: new.ratio_power(v, s, p),
            )
            a = np.array([float(s), float(p)])
            for how in (grad, hessian):
                q = lambda m: how(
                    lambda t: anp.sum(m.ratio_power(v, t[0], t[1]))
                )(a)
                same(
                    ("slope", how.__name__, s, p, v),
                    lambda: q(old),
                    lambda: q(new),
                )
        q = lambda m: grad(lambda t: anp.sum(m.log_ratio(v, t)))(float(s))
        same(("slope log", s, v), lambda: q(old), lambda: q(new))
        w = np.asarray(v, float)
        same(
            ("dx", s, v),
            lambda: elementwise_grad(lambda t: old.ratio_power(t, s, 0.6))(w),
            lambda: elementwise_grad(lambda t: new.ratio_power(t, s, 0.6))(w),
        )
    # scales and powers by row
    if x.size:
        S, P = float(s) * np.ones(x.size), rng.uniform(0.05, 4, x.size)
        same(
            ("rows", s),
            lambda: old.ratio_power(x, S, P),
            lambda: new.ratio_power(x, S, P),
        )
        same(
            ("rows log", s),
            lambda: old.log_ratio(x, S),
            lambda: new.log_ratio(x, S),
        )
print("ratio_power, log_ratio: the same bits in", checked, "comparisons")
# 2. the others: the same text
import ast


def parts(p):
    return {
        n.name: ast.dump(n)
        for n in ast.parse(open(p).read()).body
        if hasattr(n, "name")
    }


a, b = parts(sys.argv[1]), parts(new.__file__)
print(
    "functions whose code differs:",
    sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k)),
    "of",
    len(b),
)
# 3. the join: second derivatives beside the exact ones, on each side of it
# (from a scale of 1e50 the older path's are wrong: x / s^2 squared is 0)
worst = {}


def note(k, v):
    worst[k] = max(worst.get(k, 0), float(v))


for s in (1.0, 12.5, 1e5, 7e-9, 1e79):
    for p in (0.05, 0.6, 1.0, 2.0, -0.95):
        lo, hi = np.nextafter(LIMIT, 0) * s, np.nextafter(LIMIT, 1) * s * (
            1 + 4e-16
        )
        for k, f in (
            (
                "ratio_power",
                lambda x, t: new.ratio_power(np.array([x]), t[0], t[1])[0],
            ),
            ("log_ratio", lambda x, t: new.log_ratio(np.array([x]), t[0])[0]),
        ):
            t = np.array([s, p])
            u, v = f(lo, t), f(hi, t)
            note(k, abs(u / v - 1))
            u, v = grad(lambda t: f(lo, t))(t), grad(lambda t: f(hi, t))(t)
            m = v != 0
            note(k + " slope", np.max(abs(u[m] / v[m] - 1)))
            u, v = hessian(lambda t: f(lo, t))(t), hessian(lambda t: f(hi, t))(
                t
            )
            m = v != 0
            if m.any():
                note(k + " second", np.max(abs(u[m] / v[m] - 1)))
print(
    "largest relative step at the limit:",
    {k: f"{v:.1e}" for k, v in worst.items()},
)

for s in (1.0, 12.5, 1e5, 7e-9, 1e30, 1e50, 1e79):
    w = [0, 0, 0]
    for p in (0.05, 0.6, 1.0, 2.0, -0.95):
        for q, side in ((0.999999, 0), (1.000001, 1), (1e40, 2)):
            x = np.array([1e-100 * q * s])
            r = np.log(x[0]) - np.log(s)
            g = np.exp(p * r)
            H = hessian(lambda t: new.ratio_power(x, t[0], t[1])[0])(
                np.array([s, p])
            )
            # exact: g_ss=p(p+1)g/s^2, g_sp=-(1+p r)g/s, g_pp=r^2 g ; compare s-scaled
            T = np.array(
                [
                    [p * (p + 1) * g, -(1 + p * r) * g],
                    [-(1 + p * r) * g, r * r * g],
                ]
            )
            D = np.diag([s, 1.0])
            E = D @ H @ D
            w[side] = max(w[side], np.max(abs(E / T - 1)))
    L = [
        float(
            hessian(
                lambda t: new.log_ratio(np.array([1e-100 * q * s]), t[0])[0]
            )(np.array([s]))[0, 0]
        )
        * s
        * s
        for q in (0.999999, 1.000001, 1e40)
    ]
    print(
        s,
        "error of second derivatives: just below, just above, far above",
        ["%.1e" % v for v in w],
        "log_ratio s^2 l'' (exact 1)",
        L,
    )
