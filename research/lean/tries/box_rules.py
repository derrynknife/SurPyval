"""The rules of the Lean file GeneralProverRanges (`Works`) and the claim
`slopes_say`, held to the package's own ranges (surpyval.utils.enclosures) on
random formulas, boxes and pairs of points. The values are worked out with 200
digits and the page's conventions (0 times infinity is 0, infinity less
infinity is infinity, t^p of a t below 0 is -|t|^p).

    PYTHONPATH=. python research/lean/tries/box_rules.py
"""

import warnings

import mpmath as mp
import numpy as np

from surpyval.utils import enclosures as en
from surpyval.utils.box_proof import evaluate

warnings.simplefilter("ignore")
mp.mp.dps = 200
rng = np.random.default_rng(20261229)
INF = mp.inf


def plus(a, b):
    return INF if INF in (a, b) else a + b


def times(a, b):
    return mp.mpf(0) if a == 0 or b == 0 else a * b


def exp(a):
    return mp.mpf(0) if a == -INF else INF if a == INF else mp.exp(a)


def log(a):
    return -INF if a <= 0 else INF if a == INF else mp.log(a)


def softplus(a):
    return INF if a == INF else mp.mpf(0) if a == -INF else mp.log1p(mp.exp(a))


def log1mexp(a):
    return -INF if a <= 0 else mp.mpf(0) if a == INF else mp.log(-mp.expm1(-a))


def inverse(a):
    return INF if a == 0 else mp.mpf(0) if abs(a) == INF else 1 / a


def power(a, p):
    if p == 0:
        return mp.mpf(1)
    if a == 0:
        return mp.mpf(0) if p > 0 else INF
    if abs(p) == INF or a == INF:
        return None  # (not a case of the Lean rule)
    return a**p if a > 0 else -(abs(a) ** p)


def lse(rows):
    if INF in rows:
        return INF
    total = sum(exp(a) for a in rows)
    return log(total)


def log_ndtr(a):
    if abs(a) == INF:
        return mp.mpf(0) if a > 0 else -INF
    if abs(a) > 1e6:
        return None
    return mp.log(mp.ncdf(a)) if a < 0 else mp.log1p(-mp.ncdf(-a))


def exp_ratio(a):
    if a == 0:
        return mp.mpf(1)
    return (
        (mp.mpf(0) if a > 0 else INF) if abs(a) == INF else -mp.expm1(-a) / a
    )


def log1p_ratio(a):
    if a == 0:
        return mp.mpf(1)
    if a < -1:
        return None  # (outside its domain)
    return INF if a == -1 else mp.mpf(0) if a == INF else mp.log1p(a) / a


def gammaln(a):
    if a < 0:
        return None  # (outside its domain)
    return INF if a in (0, INF) else mp.loggamma(a)


def above_0(x):
    """The larger of ``x`` and 0, in two ways."""
    return en.intersect(en.exp(en.log(x)), x + en.exp(en.log(-x)))


def between(a, b):
    """``log(Phi(a + e^b) - Phi(a))``"""
    end = plus(a, exp(b))
    if INF in (abs(a), abs(end)) or max(abs(a), abs(end)) > 1e6:
        return None
    if end == a:
        return -INF
    if a > 0:
        a, end = -end, -a
    return log(mp.ncdf(end) - mp.ncdf(a))


ONE = {
    "log_ndtr": (en.log_ndtr, log_ndtr),
    "exp_ratio": (en.exp_ratio, exp_ratio),
    "log1p_ratio": (en.log1p_ratio, log1p_ratio),
    "gammaln": (en.gammaln, gammaln),
    "above_0": (above_0, lambda a: max(a, mp.mpf(0))),
    "exp": (en.exp, exp),
    "log": (en.log, log),
    "softplus": (en.softplus, softplus),
    "log1mexp": (en.log1mexp, log1mexp),
    "square": (lambda x: x.square(), lambda a: times(a, a)),
    "inverse": (lambda x: x.inverse(), inverse),
}


def formula(depth):
    """A formula as (its text, its ranges, its value)."""
    if depth == 0 or rng.random() < 0.15:
        if rng.random() < 0.8:
            i = int(rng.integers(2))
            return f"p{i}", lambda p: p[i] + 0.0, lambda x: mp.mpf(x[i])
        c = float(rng.choice((-2, -1, 0, 0.5, 1, 3)))
        return str(c), lambda p: p[0] * 0.0 + c, lambda x: mp.mpf(c)
    kind = rng.choice(("+", "*", "f", "f", "f", "f", "^", "lse", "between"))
    a, A, va = formula(depth - 1)
    if kind == "f":
        name = str(rng.choice(list(ONE)))
        r, v = ONE[name]
        return f"{name}({a})", lambda p: r(A(p)), lambda x: through(v, va(x))
    b, B, vb = formula(depth - 1)
    if kind == "+":
        return (
            f"({a}+{b})",
            lambda p: A(p) + B(p),
            lambda x: two(plus, va, vb, x),
        )
    if kind == "*":
        return (
            f"({a}*{b})",
            lambda p: A(p) * B(p),
            lambda x: two(times, va, vb, x),
        )
    if kind == "between":
        return (
            f"between({a},{b})",
            lambda p: en.log_ndtr_between(A(p), A(p) + en.exp(B(p))),
            lambda x: two(between, va, vb, x),
        )
    if kind == "^":
        return (
            f"({a}^{b})",
            lambda p: en.power(A(p), B(p)),
            lambda x: two(power, va, vb, x),
        )
    return (
        f"lse({a},{b})",
        lambda p: en.log_sum_exp(joined(A(p), B(p))),
        lambda x: two(lambda s, t: lse([s, t]), va, vb, x),
    )


def through(f, a):
    return None if a is None else f(a)


def two(f, va, vb, x):
    a, b = va(x), vb(x)
    return None if a is None or b is None else f(a, b)


def joined(a, b):
    """Two parts as two rows."""

    def cat(x, y):
        shape = np.broadcast_shapes(x.shape, y.shape, (1, 1))
        lo = [np.broadcast_to(v.lo, shape) for v in (x, y)]
        hi = [np.broadcast_to(v.hi, shape) for v in (x, y)]
        return en.Iv(np.concatenate(lo, -1), np.concatenate(hi, -1))

    zero = en.Iv(0.0)
    keys = sorted({*a.g, *b.g})
    pairs = sorted({*a.h, *b.h})
    return en.Jet(
        cat(a.v, b.v),
        {k: cat(a.g.get(k, zero), b.g.get(k, zero)) for k in keys},
        {k: cat(a.h.get(k, zero), b.h.get(k, zero)) for k in pairs},
        2,
    )


tried = pairs = infinite = bounded = 0
wrong = []
for rep in range(6000):
    text, ranges, value = formula(int(rng.integers(1, 4)))
    ends = np.sort(rng.choice((-2, -1, -0.5, 0, 0.5, 1, 2, 3), (2, 2)), axis=1)
    lo, hi = ends[:, 0], ends[:, 1]
    out = evaluate(ranges, lo[None].astype(float), hi[None].astype(float), 1)
    L, D = out.value, out.slope
    tried += 1
    for i in range(2):
        if lo[i] == hi[i]:
            continue
        low, high = float(D.lo[0, i]), float(D.hi[0, i])
        bounded += np.isfinite([low, high]).all()
        for _ in range(6):
            x = lo + (hi - lo) * rng.choice((0, 0.25, 0.5, 1), 2)
            s, t = np.sort(
                lo[i] + (hi[i] - lo[i]) * rng.choice((0, 0.25, 0.5, 1), 2)
            )
            if s == t:
                continue
            x, y = x.copy(), x.copy()
            x[i], y[i] = s, t
            a, b = value(x), value(y)
            if a is None or b is None:
                continue
            pairs += 1
            if not (L.lo[0] <= a <= L.hi[0] and L.lo[0] <= b <= L.hi[0]):
                wrong.append(("value", text, lo, hi, x, y, a, b))
                continue
            if abs(a) == INF and a == b:
                infinite += 1
                continue
            q = (
                b - a
                if INF not in (abs(a), abs(b))
                else (b if b != a and abs(b) == INF else -a)
            )
            q = q / (t - s)
            if not low <= q <= high:
                wrong.append(("slope", text, lo, hi, x, y, a, b, low, high))
print(f"{tried} formulas, {pairs} pairs, {infinite} the same infinity")
print(f"{bounded} ranges of slopes with two ends; wrong: {len(wrong)}")
for w in wrong[:8]:
    print(w)
