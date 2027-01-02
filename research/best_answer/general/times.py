"""``python times.py CASE SIZES...``: seconds of the proof, beside those of
SurPyval's fit, by number of rows (one sample a size, seed 5), on one core."""

import sys
import time
import warnings

import cases
import numpy as np

from surpyval import MixtureModel, Weibull, WeibullFrailty
from surpyval.recurrent import GeneralizedRenewal, GoelOkumoto
from surpyval.utils import box_proof as bp
from surpyval.utils import enclosures as en

warnings.simplefilter("ignore")


def timed(f, *a, **k):
    t = time.perf_counter()
    return f(*a, **k), time.perf_counter() - t


def go(n, rng):
    x = np.sort(-np.log(1 - rng.uniform(size=n) * (1 - np.exp(-1.2))) / 1.2)
    _, fit = timed(GoelOkumoto.fit, np.r_[x, 1.0], c=[0] * n + [1])
    return fit, *timed(cases.goel_okumoto, x, [0], [1.0])


def kijima(n, rng):
    x, item = [], []
    for i in range(max(1, n // 6)):
        t = 0.0
        for _ in range(6):
            v = 0.5 * t
            t += (v**1.8 + rng.exponential()) ** (1 / 1.8) - v
            x.append(t)
            item.append(i)
    x, item = np.array(x), np.array(item)
    c = np.zeros(x.size, int)
    _, fit = timed(GeneralizedRenewal.fit, x, item, c)
    return fit, *timed(cases.kijima_one, x, item, c)


def frailty(n, rng):
    g = np.repeat(np.arange(n // 5), 5)
    u = rng.gamma(2.0, 0.5, n // 5)[g]
    x = (rng.exponential(size=g.size) / u) ** 0.5
    c = (x > 1.5).astype(int)
    x = np.minimum(x, 1.5)
    _, fit = timed(WeibullFrailty.fit, x, c=c, groups=g)
    return fit, *timed(cases.weibull_gamma_frailty, x, c, g)


def mixture(n, rng):
    x = np.r_[10 * rng.weibull(3, n // 2), 40 * rng.weibull(5, n - n // 2)]
    m = MixtureModel(dist=Weibull, m=2)
    _, fit = timed(m.fit, x)
    start = [m.w[0], *m.params[0], *m.params[1]]
    return fit, *timed(cases.two_weibulls, x, start)


def offset(n, rng):
    x = 10 + 20 * rng.weibull(2.2, n)
    m, fit = timed(Weibull.fit, x, offset=True)
    return fit, *timed(cases.weibull_offset, x, [m.alpha, m.beta, m.gamma])


def dimensions(d, rng):
    """No model: the log of three normal bumps in ``d`` parameters, 20 rows
    each of them, over a region 8 wide in units of a bump's own width."""
    centre = rng.uniform(-3, 3, (3, d))
    rows = np.full(20, 0.05)

    def terms(p):
        out = None
        for c, w in zip(centre, (0.0, -0.4, -0.8)):
            one = w
            for i in range(d):
                one = one - 0.5 * (p[i] - c[i]).square()
            out = one if out is None else en.logaddexp(out, one)
        return rows * out

    at = bp.climb(terms, centre[0])
    f = bp.prove_maximum
    found, t = timed(f, terms, at, [-4.0] * d, [4.0] * d, -np.inf)
    out = dict(status=found.status, boxes=found.search.boxes)
    return np.nan, out, t


if __name__ == "__main__":
    for n in map(int, sys.argv[2:]):
        rng = np.random.default_rng([5, n])
        fit, out, t = globals()[sys.argv[1]](n, rng)
        print(
            f"{sys.argv[1]:10} {n:7d}  fit {fit:7.2f}  proof {t:7.2f}  "
            f"{out['status']}  {out.get('why', '')} boxes {out.get('boxes')}",
            flush=True,
        )
