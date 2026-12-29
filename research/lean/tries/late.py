"""The definitions of the Lean files LateLastShape, LateHalleyNumbers,
LateZeros, LateShare and LateShareWeibull, worked out from their words and
held to the package on random rows:

    PYTHONPATH=. python research/lean/tries/late.py
"""

import numpy as np
from scipy.integrate import quad

import surpyval as sp
from surpyval.univariate.parametric.fitters import direct_shape as ds
from surpyval.utils.no_maximum import NoFiniteMaximumError

rng = np.random.default_rng(20261229)
worst = {}


def held(name, mine, its, size=1.0):
    off = abs(mine - its) / max(abs(size), abs(its), 1e-300)
    worst[name] = max(worst.get(name, 0.0), float(off))


def halley_log(x, y, z):
    product = 1 + x
    h, g = np.log(product), (y - 1) / product
    slope, bend = 1 + g, g + (z + 2) / product - g * g
    return 2 * -h * slope / (2 * slope**2 - h * bend)


def moments(rows, b):
    """tiltMean, tiltVar and tiltThird of watchMeasure, by quadrature."""

    def integral(f):
        total = 0.0
        for l, last, n in rows:
            low = np.log(l) if l > 0 else np.log(last) - 45 / b
            total += (
                n
                * quad(
                    f, low, np.log(last), epsabs=0, epsrel=1e-12, limit=400
                )[0]
            )
        return total

    top = max(np.log(last) for _, last, _ in rows)
    size = integral(lambda t: np.exp(b * (t - top)))
    mean = integral(lambda t: t * np.exp(b * (t - top))) / size
    return (mean,) + tuple(
        integral(lambda t: (t - mean) ** k * np.exp(b * (t - top))) / size
        for k in (2, 3)
    )


def dens(a, b, x):
    return b / a * (x / a) ** (b - 1) * np.exp(-((x / a) ** b))


def surv(a, b, x):
    return np.exp(-((x / a) ** b))


for rep in range(300):
    k = int(rng.integers(3, 9))
    x = np.round(10 * rng.random(k) + 0.1, 2)
    c = (rng.random(k) < 0.4).astype(int)
    c[:2], x[1] = 0, x[0] + 1
    n = rng.integers(1, 5, k)
    late = rng.random(k) < (0, 0.5, 1)[rep % 3]
    entry = np.where(late, np.round(x * rng.uniform(0.1, 0.9, k), 3), 0.0)
    rows = list(zip(entry, x, n))
    failed = c == 0
    m = np.average(np.log(x[failed]), weights=n[failed])

    # one look: lateF, tiltVar, tiltThird
    b = rng.uniform(0.3, 6)
    u = np.log(x) - m
    long = np.where(late, np.log(x) - np.log(np.where(late, entry, 1)), np.inf)
    now = np.array([b])
    args = u[None], n[None].astype(float), np.array([u.max()]), now
    at = ds._look_late(*args, long[None])
    mean, second, third = moments(rows, b)
    held("lateF", mean - m, at.mean[0], 1.0)
    held("tiltVar", second, at.second[0])
    held("tiltThird", third, at.third[0], second**1.5)
    # the steps
    F = at.mean[0]
    if 1 + b * F > 0:
        step = halley_log(b * F, b**2 * at.second[0], b**3 * at.third[0])
        held("halleyLog", np.exp(step), ds._factor(now, at)[0])
    held(
        "halleyPlace",
        2 * F * second / (2 * second**2 - F * third),
        ds._step(at)[0],
    )

    # the size q and what is lost: the gap that the fit reports is not
    # below what the best shape has more
    found = ds.shapes_of(u, failed, n[None], long)
    if np.isfinite(found.shape[0]):
        held("the root", moments(rows, found.shape[0])[0] - m, 0.0, 1.0)

    # (a scale at which no factor is below what a double can hold)
    # zeros split off: the likelihood of the package, a product
    a, f0 = 10 * rng.uniform(1, 3), rng.uniform(0.05, 0.9)
    z = int(rng.integers(1, 5))
    data = dict(
        x=np.r_[0.0, x],
        c=np.r_[0, c],
        n=np.r_[z, n],
        tl=np.r_[-np.inf, np.where(late, entry, -np.inf)],
    )
    if late.all():
        continue
    try:
        model = sp.Weibull.fit(**data, zi=True)
    except NoFiniteMaximumError:
        continue
    seen = np.where(failed, dens(a, b, x), surv(a, b, x))
    each = (1 - f0) * seen
    each = np.where(entry == 0, each, each / ((1 - f0) * surv(a, b, entry)))
    mine = z * np.log(f0) + np.sum(n * np.log(each))
    held("ziChance", mine, model.log_likelihood_at([a, b, f0]))

    # a limited share, all running at one age
    T, run = float(x.max() + 1), int(rng.integers(1, 30))
    p = rng.uniform(0.2, 0.99)
    try:
        model = sp.Weibull.fit(
            np.r_[x, T], np.r_[0 * c, 1], np.r_[n, run], lfp=True
        )
    except NoFiniteMaximumError:
        continue
    mine = np.sum(n * np.log(p * dens(a, b, x)))
    mine += run * np.log(1 - p * (1 - surv(a, b, T)))
    held("likelihood (share)", mine, model.log_likelihood_at([a, b, p]))

for name, off in worst.items():
    print(f"{name:20s} {off:.1e}")
