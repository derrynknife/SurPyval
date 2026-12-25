"""Concavity of `life_only.md`, tested: on random pairs of points of the coordinates, the log-likelihood of a
row at the middle against the mean of its ends, in 60 digits. The formulas are in the parameters, as anyone would
write them, not in the coordinates. The controls are cases where the notes say that it fails."""

import mpmath as mp
import numpy as np

mp.mp.dps = 60
SEED, PAIRS = 400, 400


def logistic(p, y, Z):
    a, b, g = p[0], p[1], p[2]
    return 1 / (1 + (mp.exp(y) / (a * mp.exp(-Z * g))) ** (-b))


def back_ll(t):
    return mp.exp(-t[0] / t[1]), t[1], t[2] / t[1]


def ll_row(kind):
    def f(t, row):
        p = back_ll(t)
        a, b, g = p
        y, y2, Z = row
        F = lambda v: logistic(p, v, Z)
        if kind == "exact":
            r = mp.exp(y) / (a * mp.exp(-Z * g))
            return mp.log(b / mp.exp(y)) + b * mp.log(r) - 2 * mp.log(1 + r**b)
        if kind == "right":
            return mp.log(1 - F(y))
        if kind == "left":
            return mp.log(F(y))
        if kind == "interval":
            return mp.log(F(y2) - F(y))
        # a failure at y2, seen from y on
        return ll_row("exact")(t, (y2, y2, Z)) - mp.log(1 - F(y))

    return f


def gamma_row(kind):
    def f(t, row):
        y, _, Z = row
        al = t[0]
        rate = al * mp.exp(t[1] / al) * mp.exp(Z * t[2] / al)
        x = mp.exp(y)
        if kind == "exact":
            return al * mp.log(rate) - mp.loggamma(al) + (al - 1) * y - rate * x
        return mp.log(mp.gammainc(al, rate * x, regularized=True))

    return f


def lognormal_window(t, row):
    # (mu / s^2, 1 / (2 s^2), g / s^2); failed at y, windows (y - .7, y2 + .4)
    y, y2, Z = row
    s = 1 / mp.sqrt(2 * t[1])
    mu = (t[0] + Z * t[2]) * s**2
    low, high = (y - mp.mpf("0.7") - mu) / s, (y2 + mp.mpf("0.4") - mu) / s
    if low > 0:
        low, high = -high, -low
    return -(((y - mu) / s) ** 2) / 2 - mp.log(s) - mp.log(mp.ncdf(high) - mp.ncdf(low))


def test(name, f, positive, rng):
    worst, broken = mp.inf, 0
    for _ in range(PAIRS):
        t1, t2 = rng.normal(0, 2, 3), rng.normal(0, 2, 3)
        t1[positive], t2[positive] = np.exp(rng.normal(0, 1, 2))
        y = rng.normal(0, 1)
        row = [mp.mpf(float(v)) for v in (y, y + rng.exponential(1) + 0.01, rng.normal())]
        one, two = ([mp.mpf(float(v)) for v in t] for t in (t1, t2))
        middle = [(u + v) / 2 for u, v in zip(one, two)]
        over = f(middle, row) - (f(one, row) + f(two, row)) / 2
        worst = min(worst, over)
        broken += over < -mp.mpf(10) ** -40
    print(f"{name:42s} broken {broken:4d} of {PAIRS}, least {mp.nstr(worst, 4)}", flush=True)


CASES = [(f"LogLogistic, {k}", ll_row(k), 1) for k in ("exact", "right", "left", "interval")]
CASES += [("Gamma, exact", gamma_row("exact"), 0), ("LogNormal, exact in a window", lognormal_window, 1)]
CONTROLS = [("LogLogistic, late entry", ll_row("entry"), 1), ("Gamma, running", gamma_row("right"), 0)]
for i, (name, f, positive) in enumerate(CASES + CONTROLS):
    if i == len(CASES):
        print("controls, which should break:")
    test(name, f, positive, np.random.default_rng([SEED, i]))
