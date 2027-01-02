"""Theorems 6 to 9 of docs/proofs/weibull_direct_late.rst against the package.
A look for mistakes, not a proof.

    python other_laws.py
"""

import math
import warnings

import numpy as np
from late import Watched
from scipy.optimize import brentq, minimize

import surpyval as sp
from surpyval import recurrent as rec

warnings.simplefilter("ignore")
g = np.random.default_rng(24079)
_X, _W = np.polynomial.legendre.leggauss(60)


def root(low, high, events, k=lambda t: 1.0 + 0 * t, s=lambda t: t):
    """The theta of Theorem 6, for units watched from low to high."""
    mid, half = (low + high) / 2, (high - low) / 2
    t = (mid[:, None] + half[:, None] * _X).ravel()
    w = (half[:, None] * _W).ravel() * k(t)
    v, bar = s(t), np.mean(s(events))

    def F(theta):
        e = theta * v
        e = w * np.exp(e - e.max())
        return e @ v / e.sum() - bar

    a = 1.0 / np.ptp(v)
    while F(-a) > 0:
        a *= 2
    c = 1.0 / np.ptp(v)
    while F(c) < 0:
        c *= 2
    return brentq(F, -a, c, xtol=1e-14), F(0.0)


def off(a, b):
    return abs(a - b) / max(abs(b), 1e-3)


def gompertz():
    worst, signs = 0.0, 0
    for _ in range(40):
        n = int(g.integers(8, 60))
        x = g.weibull(g.choice([0.7, 1.5, 4]), n) * 10
        a = np.where(g.random(n) < 0.5, 0, x * g.random(n))
        c = (g.random(n) < 0.3).astype(int)
        if (c == 0).sum() < 3 or x[c == 0].min() == x.max():
            continue
        theta, F0 = root(a, x, x[c == 0])
        signs += (theta > 0) != (F0 < 0)
        fit = sp.Gompertz.fit(x, c=c, tl=a)
        worst = max(worst, off(fit.params[0], theta))
    print("Gompertz: shape off by at most", worst, "; wrong signs", signs)


def processes():
    worst = dict.fromkeys(("CoxLewis", "GoelOkumoto", "Yamada", "Rayleigh"), 0)
    for _ in range(30):
        T = 100.0
        n = int(g.integers(10, 60))
        up = np.sort(T * g.random(n))
        down = np.sort(T * g.beta(1, 2.5, n))
        zero, end = np.zeros(1), np.full(1, T)
        x, c = np.append(up, T), np.append(np.zeros(n, int), 1)
        fit = rec.CoxLewis.fit(x, c=c)
        theta = root(zero, end, up)[0]
        worst["CoxLewis"] = max(worst["CoxLewis"], off(fit.params[1], theta))
        x = np.append(down, T)
        for name, law, k, s in (
            ("GoelOkumoto", rec.GoelOkumoto, lambda t: 1 + 0 * t, lambda t: t),
            ("Yamada", rec.YamadaDelayedS, lambda t: t, lambda t: t),
            ("Rayleigh", rec.RayleighDefects, lambda t: t, lambda t: t**2),
        ):
            theta = root(zero, end, down, k, s)[0]
            if theta >= 0:
                continue
            b = float(law.fit(x, c=c).params[1])
            want = -theta
            if name == "Rayleigh":
                # (its second number is a time)
                want = 1 / math.sqrt(2 * want)
            worst[name] = max(worst[name], off(b, want))
    print("processes, off by at most:", worst)


def one_covariate():
    worst = 0.0
    for _ in range(30):
        n = int(g.integers(10, 60))
        z = g.normal(size=n)
        x = g.exponential(size=n) * np.exp(-0.5 * z)
        c = (g.random(n) < 0.3).astype(int)
        bar = z[c == 0].mean()

        def F(theta):
            w = x * np.exp(theta * z)
            return w @ z / w.sum() - bar

        theta = brentq(F, -60, 60, xtol=1e-14)
        fit = sp.ExponentialPH.fit(x, Z=z[:, None], c=c)
        worst = max(worst, off(float(np.ravel(fit.params)[-1]), theta))
    print("ExponentialPH, one covariate, off by at most:", worst)


def zeros():
    worst = 0.0
    for _ in range(15):
        n, z = int(g.integers(10, 40)), int(g.integers(1, 9))
        x, c = g.weibull(1.5, n) * 10, (g.random(n) < 0.3).astype(int)
        plain = sp.Weibull.fit(x, c=c)
        both = sp.Weibull.fit(
            np.append(np.zeros(z), x), c=np.append([0] * z, c), zi=True
        )
        worst = max(worst, off(both.f0, z / (z + n)))
        worst = max(
            worst, *(off(a, b) for a, b in zip(both.params, plain.params))
        )
    print("zeros, off by at most:", worst)


def limited():
    """Theorems 8 and 9 against searches from many starts."""
    wrong = done = inner = two = 0
    for i in range(300):
        n = int(g.integers(5, 60))
        shape, share = g.choice([0.6, 1.5, 4]), g.choice([1.0, 0.7, 0.3])
        x = np.where(g.random(n) < share, g.weibull(shape, n), np.inf)
        T = g.choice([0.4, 1.0, 1.8])
        fails = x[x < T]
        m = n - len(fails)
        if len(fails) < 3 or m < 1:
            continue
        r = len(fails)
        rows = np.append(fails, T), np.append(np.ones(r), 0), 0.0
        some = Watched(*rows, n=np.append(np.ones(r), m))
        t = np.log(fails / T)
        b1 = some.shape()[0]
        c1 = r / (np.exp(b1 * t).sum() + m)
        edge = 1 - math.exp(-c1) <= r / n

        def loss(v):
            b, c, p = math.exp(v[0]), math.exp(v[1]), 1 / (1 + math.exp(-v[2]))
            up = (
                r * math.log(p * b * c) + b * t.sum() - c * np.exp(b * t).sum()
            )
            return -(up + m * math.log1p(-p * -math.expm1(-c)))

        def plain(b):
            c = r / (np.exp(b * t).sum() + m)
            return r * math.log(b * c) + b * t.sum() - r

        best, tops = -np.inf, []
        for b in (0.3 * b1, b1, 3 * b1):
            for c in (0.1, 1, 5):
                # (from nine starts)
                start = [math.log(b), math.log(c), 0.5]
                found = minimize(
                    loss,
                    start,
                    method="Nelder-Mead",
                    options=dict(maxiter=4000, xatol=1e-9, fatol=1e-12),
                )
                tops.append(-found.fun)
                best = max(best, -found.fun)
        done += 1
        inner += not edge
        # at the edge nothing is above the plain fit; else something is
        above = best > plain(b1) + 1e-7
        wrong += above == edge
        two += edge and above
    print(
        "limited share, Weibull:",
        done,
        "samples,",
        inner,
        "with p < 1,",
        wrong,
        "against the condition (",
        two,
        "with a better inner one)",
    )


if __name__ == "__main__":
    gompertz()
    processes()
    one_covariate()
    zeros()
    limited()
