"""A look for mistakes in Theorems 27 to 30 and Lemma D of
docs/proofs/other_measures.rst. Not a proof of any.

    python check_theorems.py
"""

import numpy as np

import surpyval as sp
from surpyval.univariate.nonparametric import plotting_positions

RULES = ["Nelson-Aalen", "Kaplan-Meier", "Fleming-Harrington", "Blom"]
RULES += ["Benard", "Hazen", "Midpoint", "Mean", "Larsen", "Gringorten"]
rng = np.random.default_rng(27)


def sample(n):
    x, end = rng.weibull(1.0, n), 2.0 * rng.weibull(0.7, n)
    kind = rng.integers(3)
    if kind == 0:
        return x, np.zeros(n, int)
    end = end if kind == 1 else np.full(n, 0.8)
    return np.minimum(x, end), (x > end).astype(int)


# Lemma D, and that the package's mean order numbers are the page's
least, off = {rule: 1.0 for rule in RULES}, 0.0
for _ in range(3000):
    x, c = sample(int(rng.integers(2, 60)))
    n, R = len(x), int(np.sum(c == 0))
    if not R:
        continue
    order = np.lexsort((c, x))
    on_test = n - np.flatnonzero(c[order] == 0)
    j = np.arange(1, R + 1)
    for rule in RULES:
        _, _, d, F = plotting_positions(x, c, heuristic=rule)
        F = F[d > 0]
        with np.errstate(all="ignore"):
            room = np.minimum(F * n / j, (1 - F) * R / (R - j + 1))
        least[rule] = min(least[rule], np.min(room[F < 1], initial=1.0))
    rank = (n + 1) * (1 - np.cumprod(on_test / (on_test + 1)))
    _, _, d, F = plotting_positions(x, c, heuristic="Mean")
    off = max(off, np.max(np.abs(F[d > 0] - rank / (n + 1))))
print(
    "Lemma D, the least kappa met:", {k: round(v, 3) for k, v in least.items()}
)
print("mean order numbers, largest difference:", off)

# Theorems 27 and 28
worst = np.zeros(3)
for _ in range(300):
    x, c = sample(12)
    if np.sum(c == 0) < 3:
        continue
    u, b = rng.normal(0, 3), np.exp(rng.normal())
    fits = {}
    for rr in "yx":
        for rule in ("Nelson-Aalen", "Blom"):
            a0, b0 = sp.Weibull.fit(
                x, c=c, how="MPP", rr=rr, heuristic=rule
            ).params
            y = np.exp(u) * x**b
            a1, b1 = sp.Weibull.fit(
                y, c=c, how="MPP", rr=rr, heuristic=rule
            ).params
            fits[rr, rule] = b0
            worst[0] = max(worst[0], abs(b1 * b / b0 - 1))
            worst[1] = max(worst[1], abs(np.log(a1) - u - b * np.log(a0)))
    _, _, d, F = plotting_positions(x, c, heuristic="Blom")
    X, Y = np.log(np.sort(x[c == 0])), np.log(-np.log1p(-F[d > 0]))
    r2 = np.corrcoef(X, Y)[0, 1] ** 2
    worst[2] = max(
        worst[2], abs(fits["y", "Blom"] / fits["x", "Blom"] / r2 - 1)
    )
print("Theorem 27 (b, u) and 28, the largest errors:", worst)

# Theorem 29: random censoring, both directions
for n in (100, 10_000, 1_000_000):
    x, end = 5.0 * rng.weibull(2.0, n), rng.weibull(1.0, n) * 6.0
    c = (x > end).astype(int)
    print(
        n,
        *(
            sp.Weibull.fit(np.minimum(x, end), c=c, how="MPP", rr=rr).params
            for rr in "yx"
        ),
    )

# Theorem 30, against a scan of the offsets
wrong = seen = 0
for _ in range(2000):
    x, q = np.cumsum(rng.exponential(size=3) ** 2), np.cumsum(
        rng.exponential(size=3)
    )
    # (from the first age, by log1p: far below the ages the plain logs of
    # x - gamma have no digits of their differences left)
    room = np.geomspace(1e-90, 1e4, 20000) * np.ptp(x)
    X = np.log1p((x - x[0]) / room[:, None])
    X = X - X.mean(1, keepdims=True)
    v = q - q.mean()
    r = X @ v / np.sqrt(np.sum(X * X, 1) * (v @ v))
    top = int(np.argmax(r))
    ends = (q[2] - q[1]) / (q[1] - q[0]), (x[2] - x[1]) / (x[1] - x[0])
    if abs(np.log(ends[0] / ends[1])) < 0.01 or ends[0] < 0.1:
        continue
    seen += 1
    turns = np.sum((r[1:-1] > r[:-2] + 1e-12) & (r[1:-1] > r[2:] + 1e-12))
    there = ends[0] < ends[1]
    if turns != there or (there and r[top] < 1 - 1e-4):
        wrong += 1
        print(x, q, turns, there, 1 - r[top]) if wrong < 4 else None
print("Theorem 30, disagreements:", wrong, "of", seen)

# Theorems 32 and 33: least squares
worst = np.zeros(2)
proven = 0
for _ in range(60):
    x = np.sort(rng.weibull(1.0, 12))
    r = int(rng.integers(5, 13))
    x, c = np.minimum(x, x[r - 1]), (np.arange(12) >= r).astype(int)
    u, b = rng.normal(0, 3), np.exp(rng.normal())
    one = sp.Weibull.fit(x, c=c, how="MSE")
    two = sp.Weibull.fit(np.exp(u) * x**b, c=c, how="MSE")
    if {one.maximum_check().status, two.maximum_check().status} != {"proven"}:
        continue
    proven += 1
    (a0, b0), (a1, b1) = one.params, two.params
    worst[0] = max(worst[0], abs(b1 * b / b0 - 1))
    worst[1] = max(worst[1], abs(np.log(a1) - u - b * np.log(a0)) / b)
print("Theorem 32,", proven, "pairs both proven, the largest errors:", worst)
for n in (100, 1_000, 10_000):
    x, end = 5.0 * rng.weibull(2.0, n), rng.weibull(1.0, n) * 6.0
    c = (x > end).astype(int)
    print(n, sp.Weibull.fit(np.minimum(x, end), c=c, how="MSE").params)
