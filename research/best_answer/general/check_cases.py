"""``python check_cases.py CASE FIRST LAST``: random samples of each case, the
proof, SurPyval's fit, and a search that shares no code with the proof (its
own likelihood, random points far and wide, then Nelder-Mead from the best).

A sample passes where the search finds nothing more than 1e-6 above a point
called proven, and where SurPyval's own log-likelihood agrees. It can show an
error, and proves nothing. Seeds are the sample numbers."""

import sys
import time
import warnings
from collections import Counter

import cases
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from surpyval import MixtureModel, Weibull, WeibullFrailty
from surpyval.recurrent import GeneralizedRenewal, GoelOkumoto

warnings.simplefilter("ignore")


def go(rng):
    n = int(rng.integers(3, 40))
    share, end = rng.uniform(0.3, 0.98), 10 ** rng.uniform(-1, 3)
    b = -np.log(1 - share)
    x = np.sort(-np.log(1 - rng.uniform(size=n) * share) / b) * end

    def own(p):
        a, b = p
        return n * np.log(a * b) - b * x.sum() + a * np.expm1(-b * end)

    def fit():
        m = GoelOkumoto.fit(np.r_[x, end], c=[0] * n + [1])
        return m.params

    def far():
        return n * 10 ** rng.uniform(-1, 4), 10 ** rng.uniform(-5, 2) / end

    return lambda: cases.goel_okumoto(x, [0], [end]), own, fit, far


def kijima(rng):
    items = int(rng.integers(1, 5))
    q, beta = rng.choice([0, 0.3, 1.0, 2.0]), np.exp(rng.uniform(-0.3, 1.2))
    scale = 10 ** rng.uniform(-1, 3)
    x, item, c = [], [], []
    for i in range(items):
        t = 0.0
        many = int(rng.integers(2, 9))
        for k in range(many):
            v = q * t
            gap = (v**beta + rng.exponential()) ** (1 / beta) - v
            t += gap
            last = k == many - 1 and rng.uniform() < 0.6
            x.append(t * scale)
            item.append(i)
            c.append(int(last))
    x, item, c = map(np.array, (x, item, c))
    first = np.r_[True, item[1:] != item[:-1]]
    s = np.where(first, 0.0, np.r_[0.0, x[:-1]])

    def own(p):
        q, alpha, beta = p
        u, v = (q * s + x - s) / alpha, q * s / alpha
        out = np.sum((np.log(beta / alpha) + (beta - 1) * np.log(u))[c == 0])
        # (u^beta - v^beta, which keeps its digits where the gap is short)
        r = (x - s) / np.where(first, 1.0, q * s)
        later = v**beta * np.expm1(beta * np.log1p(r))
        some = first | (v < 1e-3 * u)
        return out - np.sum(np.where(some, u**beta - v**beta, later))

    def fit():
        m = GeneralizedRenewal.fit(x, item, c)
        return (float(m.q), *map(float, m.model.params))

    def far():
        q = rng.choice([0.0, 10 ** rng.uniform(-3, 5)])
        beta = np.exp(rng.uniform(-2, 3))
        with np.errstate(all="ignore"):
            S = np.sum((q * s + x - s) ** beta - (q * s) ** beta)
        return q, (S / np.sum(c == 0)) ** (1 / beta), beta

    return lambda: cases.kijima_one(x, item, c), own, fit, far


def frailty(rng):
    G, k = int(rng.integers(3, 15)), int(rng.integers(2, 6))
    g = np.repeat(np.arange(G), k)
    theta, beta = rng.choice([0.01, 0.5, 1.5]), np.exp(rng.uniform(-0.3, 1.2))
    u = rng.gamma(1 / theta, theta, G)[g]
    x = 10 ** rng.uniform(-1, 3) * (rng.exponential(size=G * k) / u) ** (
        1 / beta
    )
    stop = np.quantile(x, rng.uniform(0.6, 1.0))
    c = (x > stop).astype(int)
    x = np.minimum(x, stop)
    D = np.bincount(g, c == 0)

    def own(p):
        alpha, beta, theta = p
        H = (x / alpha) ** beta
        out = np.sum((np.log(beta) + np.log(H) - np.log(x))[c == 0])
        H = np.bincount(g, H)
        if theta < 1e-7:
            return out - H.sum()
        r = 1 / theta
        rise = np.sum(
            [np.sum(np.log1p(theta * np.arange(d))) for d in D.astype(int)]
        )
        return out + rise - np.sum((D + r) * np.log1p(theta * H))

    def fit():
        m = WeibullFrailty.fit(x, c=c, groups=g)
        return (*map(float, m.dist_params), float(m.theta))

    def far():
        beta = np.exp(rng.uniform(-2, 3))
        theta = rng.choice([0.0, 10 ** rng.uniform(-3, 4)])
        return np.median(x) * 10 ** rng.normal(0, 1), beta, theta

    return lambda: cases.weibull_gamma_frailty(x, c, g), own, fit, far


def offset(rng):
    n = int(rng.integers(20, 200))
    a, b, g = 10 ** rng.uniform(-1, 3), rng.uniform(1.3, 4), rng.uniform(0, 3)
    x = a * (g + rng.weibull(b, n))
    m = Weibull.fit(x, offset=True)
    start = [float(m.alpha), float(m.beta), float(m.gamma)]

    def own(p):
        z = (x - p[2]) / np.exp(p[0])
        b = np.exp(p[1])
        with np.errstate(all="ignore"):
            each = p[1] - p[0] + (b - 1) * np.log(z) - z**b
        return np.sum(np.where(z > 0, each, -np.inf))

    return lambda: cases.weibull_offset(x, start), own, m


def mixture(rng):
    n = int(rng.integers(30, 200))
    k = rng.binomial(n, rng.uniform(0.25, 0.75))
    a = 10 ** rng.uniform(-1, 3) * np.array([1, np.exp(rng.uniform(0.7, 2))])
    b = np.exp(rng.uniform(0.3, 1.6, 2))
    x = np.r_[a[0] * rng.weibull(b[0], k), a[1] * rng.weibull(b[1], n - k)]
    m = MixtureModel(dist=Weibull, m=2)
    m.fit(x)
    start = [m.w[0], *m.params[0], *m.params[1]]

    def own(p):
        share = 1 / (1 + np.exp(-p[0]))
        total = 0.0
        for w, u, v in ((share, p[1], p[2]), (1 - share, p[3], p[4])):
            z, b = x / np.exp(u), np.exp(v)
            total = total + w * b / np.exp(u) * z ** (b - 1) * np.exp(-(z**b))
        return np.sum(np.log(total))

    return lambda: cases.two_weibulls(x, start), own, m


def local(case, first, last):
    """The local proofs: nothing in the box is above the fit, by random
    points of it and by a climb kept inside it, and every climb from inside
    ends at the fit."""
    tally, worst, away, times, inside = Counter(), -np.inf, 0.0, [], []
    for seed in range(first, last):
        rng = np.random.default_rng([{"offset": 4}.get(case, 5), seed])
        prove, own, m = globals()[case](rng)
        t = time.perf_counter()
        found = prove()
        times.append(time.perf_counter() - t)
        tally[found["status"] + " | " + str(m.maximum)] += 1
        if found["status"] != "local":
            print(seed, found["status"], m.maximum, found["at"])
            continue
        box, at = found["box"], found["at"]
        value = own(at)
        points = rng.uniform(box.lo, box.hi, (300, at.size))
        worst = max(worst, max(own(p) for p in points) - value - box.gap)
        half = 0.5 * (box.hi - box.lo)
        inside.append(np.min(half))
        for p in points[:3]:
            end = minimize(
                lambda u: -own(at + u * half),
                (p - at) / half,
                method="L-BFGS-B",
                bounds=[(-1, 1)] * at.size,
                options=dict(ftol=1e-15, gtol=1e-9),
            )
            worst = max(worst, -end.fun - value - box.gap)
            away = max(away, float(value + end.fun))
    print(case, dict(tally))
    print("highest in a box above its fit and gap:", worst)
    print("most a climb inside a box ends below its fit:", away)
    print("seconds: median %.3f, most %.3f" % (np.median(times), max(times)))


def main(case, first, samples):
    tally, worst, slow, times = Counter(), -np.inf, 0.0, []
    for seed in range(first, samples):
        rng = np.random.default_rng(
            [{"go": 1, "kijima": 2}.get(case, 3), seed]
        )
        prove, own, fit, far = globals()[case](rng)
        t = time.perf_counter()
        found = prove()
        times.append(time.perf_counter() - t)
        if times[-1] > 10:
            print("slow", seed, times[-1], found["boxes"], flush=True)
        word = found["status"]
        if word == "proven":
            word += ", one" if found["only_one"] else ""
            word += "" if found["exists"] else ", at a limit"
        elif found.get("why"):
            word += ": " + found["why"]
        try:
            fitted = fit()
        except Exception as e:
            fitted = None
            word += " | fit: " + type(e).__name__
        tally[word] += 1
        if found["status"] != "proven":
            print(seed, word, found.get("boxes"), flush=True)
            continue
        best = own(found["params"])

        def cost(p):
            with np.errstate(all="ignore"):
                y = own(np.abs(p))
            return -y if np.isfinite(y) else 1e300

        points = [far() for _ in range(3000)]
        order = np.argsort([cost(np.array(p, float)) for p in points])[:6]
        starts = [points[k] for k in order]
        if fitted is not None:
            starts.append(fitted)
        for p in starts:
            p = np.array(p, float)
            scale = np.where(p != 0, np.abs(p), 0.1)
            end = minimize(
                lambda r: cost(r * scale),
                p / scale,
                method="Nelder-Mead",
                options=dict(maxiter=1500, xatol=1e-9, fatol=1e-11),
            )
            over = -end.fun - best
            worst = max(worst, over)
            if over > 1e-6:
                print("HIGHER", seed, over, end.x * scale, found["params"])
        if fitted is not None and own(fitted) < best - 1e-4:
            print("the fit is short", seed, own(fitted) - best, fitted)
    print(case, dict(tally))
    print("highest above a proven point:", worst)
    print("seconds: median %.2f, most %.2f" % (np.median(times), max(times)))


if __name__ == "__main__":
    run = local if sys.argv[1] in ("offset", "mixture") else main
    run(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
