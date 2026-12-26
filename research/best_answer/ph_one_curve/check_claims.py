"""Looks for mistakes in docs/proofs/ph_one_curve.rst: Lemma 1, the middle rule
(Theorem 3) row by row against second differences, the three failures of
Theorem 5, the example with a numeric covariate and right truncation, and
Theorem 7. It proves nothing."""

import numpy as np
from mpmath import mp, mpf, exp, log, sinh, cosh, diff, quad, npdf, ncdf

mp.dps = 40
f = lambda w: w / (exp(w) - 1)
G = lambda w: w * (w - 1 + exp(-w)) / (2 * (cosh(w) - 1))
print(
    "G = -w f'",
    max(
        abs(G(mpf(w)) + mpf(w) * diff(f, mpf(w)))
        for w in (0.01, 0.5, 2, 9, 30)
    ),
)
print(
    "G'<1/2, G/w<1/2:",
    max(float(diff(G, mpf(w))) for w in np.geomspace(1e-3, 200, 400)),
    max(float(G(mpf(w)) / w) for w in np.geomspace(1e-3, 200, 400)),
)
# the row's second derivative in s against the middle rule
g = lambda H: log(1 - exp(-H))
rng = np.random.default_rng(5)
bad = 0
seen = [0, 0]


def row(th, l, a, b, r, exact):
    A = a - l
    v = -th * A
    v += log(th) if exact else (g(th * (b - a)) if b is not None else 0)
    if r is not None:
        v -= g(th * (r - l))
    return v


for _ in range(400):
    be = rng.choice([0.3, 1, 2.5])
    p = np.sort(rng.uniform(0, 3, 4))
    kind = rng.integers(0, 4)
    l, a, b, r = [mpf(float(x)) ** mpf(float(be)) for x in p]
    ex = kind == 0
    if kind == 0:
        b = a
    if kind == 1:
        l = a  # starts at entry
    if kind == 2:
        b = r  # to the end
    rule = (a + b) >= (l + r)
    sec = []
    for s in np.linspace(-9, 4, 60):
        d = mpf("1e-9")
        F = lambda s_: row(exp(s_), l, a, b if not ex else a, r, ex)
        sec.append(
            float((F(mpf(s) + d) - 2 * F(mpf(s)) + F(mpf(s) - d)) / d**2)
        )
    conc = max(sec) < 1e-12
    seen[int(rule)] += 1
    bad += conc != bool(rule)
print("middle rule: agrees but", bad, "seen (not concave, concave)", seen)
# three failures, shape 1: x=-1,0,1; ages e^-4,1,e^-4; windows to 1,inf,1
from scipy.optimize import minimize


def L(p):
    a, c = p
    ph = lambda s: s - np.exp(s - 4) - np.log(-np.expm1(-np.exp(s)))
    return a - np.exp(a) + ph(a + c) + ph(a - c)


P = set()
for x0 in ([0, 4], [0, -4], [0, 0.1], [1, 1], [0.5, -2], [0, 0]):
    o = minimize(lambda p: -L(p), x0, method="BFGS", options=dict(gtol=1e-10))
    P.add((round(o.x[0], 4), round(o.x[1], 4), round(-o.fun, 5)))
print(
    "two highest",
    P,
    "best on c=0",
    max(L((a, 0)) for a in np.linspace(-5, 3, 8001)),
)
# coordinator's example
t = np.array([1.165, 0.948, 0.017, 0.38])
r = np.array([np.inf, np.inf, 0.302, 1.233])
x = np.array([-1, 0, 0.5, -1])
n = np.array([1, 5, 5, 20])


def M(p):
    s = p[0] + p[1] * x
    H = np.exp(s)
    return float(
        n
        @ (
            s
            - H * t
            - np.where(
                np.isfinite(r),
                np.log(-np.expm1(-H * np.where(np.isfinite(r), r, 1))),
                0,
            )
        )
    )


for x0 in ([0.24, -0.27], [0.53, 6.05]):
    o = minimize(lambda p: -M(p), x0, method="BFGS")
    print("E example", o.x, -o.fun)
# normal law: every row concave in the location at held sigma, any window
worst = -9
for _ in range(300):
    p = np.sort(rng.normal(size=4) * 2)
    l, a, b, r = [mpf(float(q)) for q in p]
    k = rng.integers(0, 5)
    if k == 1:
        l = -mp.inf
    if k == 2:
        r = mp.inf
    if k == 3:
        l = a
    if k == 4:
        b = r = mp.inf
    F = lambda m: log(ncdf(b - m) - ncdf(a - m)) - log(
        ncdf(r - m) - ncdf(l - m)
    )
    for m in np.linspace(-6, 6, 13):
        d = mpf("1e-8")
        m = mpf(float(m))
        worst = max(worst, float((F(m + d) - 2 * F(m) + F(m - d)) / d**2))
print("normal law, largest second derivative", worst)

# Theorem 4: rows of one value, failures and running units, with (3) or not
bad = 0
for _ in range(120):
    n = rng.integers(1, 6, 4)
    late, x, r = np.sort(rng.uniform(0, 3, (3, 4)), axis=0)
    ends = rng.random(4) < 0.6
    fail = ends | (rng.random(4) < 0.5)
    left = np.sum((n * (late + r - 2 * x))[ends])
    right = 2 * np.sum((n * (x - late))[~ends])

    def total(s):
        out = mpf(0)
        for i in range(4):
            w = exp(s)
            out += int(n[i]) * (
                (s if fail[i] else 0)
                - w * float(x[i] - late[i])
                - (g(w * float(r[i] - late[i])) if ends[i] else 0)
            )
        return out

    d = mpf("1e-9")
    second = max(
        float((total(s + d) - 2 * total(s) + total(s - d)) / d**2)
        for s in map(mpf, np.linspace(-11, 4, 40).tolist())
    )
    bad += (second < 1e-12) != bool(left <= right)
print("rows of one value: agrees but", bad)
