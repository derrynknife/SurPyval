"""The ExpoWeibull's slope at its Fréchet limit, in 1/log mu (README,
section 8).

With mu = e^lam, beta = b / lam and log alpha = y_c - lam log(lam) / b, put
s = e^(beta (y - log alpha)) - lam. Then s = w + w^2 / (2 lam) + O(lam^-2),
with w = b (y - y_c), and log F = mu log(1 - e^-s / mu) = -e^-s + O(1/mu):
the ExpoWeibull is the Fréchet (Gumbel-max on the log age, in w) with its
scale bent by w^2 / (2 lam). So the log likelihood a row is the Fréchet's
plus c_row / lam + O(lam^-2), with

    exact:      h(w) = w + (e^-w - 1) w^2 / 2     (density: + log ds/dy = log b + w / lam)
    a range:    [f(w_b) w_b^2 / 2 - f(w_a) w_a^2 / 2] / P,   f(w) = e^-w exp(-e^-w)

(an end at 0 or infinity adds nothing), and by the envelope theorem the
profile over (alpha, beta) at mu is

    Lam(mu) = L_F + c1 / log mu + O(1 / log^2 mu),   c1 = sum of the rows' c_row

at the Fréchet fit. c1 > 0: members are above the Fréchet law for every
large mu, so where it is the best limit there is a maximum. c1 < 0: they
come to it from below.

Checked against the path in 50 digits (others.exact) on the samples whose
best limit is the Fréchet law: lam (L - L_F) tends to c1.
"""

import sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import others as o  # noqa: E402
from data import ordinary, rows  # noqa: E402

FAM = "expo_weibull"


def gumbel_f(w):
    return np.exp(-w - np.exp(-w))


def slope(R, ls, a):
    """c1 at the Fréchet fit (log s, a): rows as (lower age, upper age, n)."""
    lo, up, n = R
    c1 = 0.0
    for x0, x1, k in zip(lo, up, n):
        if x0 == x1:
            w = a * (np.log(x0) - ls)
            c1 += k * (w + (np.exp(-w) - 1) * w * w / 2)
            continue
        wa = a * (np.log(x0) - ls) if x0 > 0 else -np.inf
        wb = a * (np.log(x1) - ls) if np.isfinite(x1) else np.inf
        Fa = np.exp(-np.exp(-wa)) if np.isfinite(wa) else 0.0
        Fb = np.exp(-np.exp(-wb)) if np.isfinite(wb) else 1.0
        ga = gumbel_f(wa) * wa * wa / 2 if np.isfinite(wa) else 0.0
        gb = gumbel_f(wb) * wb * wb / 2 if np.isfinite(wb) else 0.0
        c1 += k * (gb - ga) / (Fb - Fa)
    return c1


found = 0
print("seed  rows  c1 (formula)   lam (L - L_F) at log mu = 30, 100, 1e3, 1e4, 1e5")
for seed in range(200):
    rng = np.random.default_rng([20270101, len(FAM), seed])
    y = ordinary(rng) if seed % 3 == 0 else rows(rng)
    s, e, n = y
    R = (np.where(np.isneginf(s), 0.0, np.exp(s)),
         np.where(np.isposinf(e), np.inf, np.exp(e)), n)
    if not o.test1(R):
        continue
    B, parts = o.limits_of(FAM, R)
    if parts.get("Frechet", -np.inf) < B:
        continue
    v = o._ages(R)
    ly = np.log(v)
    LF, (ls, la_) = o._climb(
        o.frechet,
        [(np.median(ly) + d, np.log(a)) for d in (-1, 0, 1) for a in (0.5, 2, 8)],
        R,
    )
    a = float(np.exp(la_))
    c1 = slope(R, ls, a)
    path = []
    for lam in (30.0, 100.0, 1e3, 1e4, 1e5):
        b = a / lam
        la = ls - np.log(lam) / b
        L = o.exact(FAM, (la, np.log(b), lam), R)
        path.append(float(lam * (L - LF)))
    print(f"{seed:4d}  {len(n):4d}  {c1: .6f}    " + "  ".join(f"{p: .6f}" for p in path), flush=True)
    found += 1
    if found == 6:
        break
