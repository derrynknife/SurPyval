"""Constant hazards with windows: random data, what the fit says, what the
proof costs, and whether a separate search finds anything higher."""

import sys, time, warnings, collections
import numpy as np
from scipy.optimize import minimize

from surpyval import ExponentialPH, ExponentialAFT, Rayleigh, Exponential
from surpyval import (
    ParametricCompetingRisks as P,
    ParametricCompetingRisksRegression as R,
)
from surpyval.univariate.competing_risks import _constant_rates as cr
from surpyval.utils.no_maximum import NoFiniteMaximumError

warnings.simplefilter("ignore")
seed, N = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
said, times = collections.Counter(), collections.defaultdict(list)
for it in range(N):
    K = int(rng.integers(2, 4))
    m = int(rng.integers(5, 60))
    p = int(rng.integers(0, 3))
    Z = np.c_[rng.normal(size=m), rng.integers(0, 2, m)][:, :p].astype(
        float
    ) * 10.0 ** rng.integers(-2, 3)
    lam = rng.exponential(1, K) + 0.1
    sd = Z.std(0) + 1e-300
    rate = lam * np.exp(Z / sd @ rng.normal(0, 0.4, (p, K)))
    T = rng.exponential(1 / rate)
    t = T.min(1)
    w = T.argmin(1)
    tl = np.where(rng.random(m) < 0.3, rng.uniform(0, 0.5, m), 0.0)
    t = t + tl
    step = rng.choice([0.2, 0.7, 2.0])
    hi = np.ceil(t / step) * step
    lo = np.maximum(hi - step, 0)
    end = rng.uniform(0.5, 5)
    u = rng.random(m)
    c = np.where(t > end, 1, np.where(u < 0.4, 0, 2))
    x = np.c_[
        np.where(
            c == 2,
            np.maximum(lo, 0),
            np.where(c == 1, np.maximum(end, tl + 0.01), t),
        ),
        np.where(c == 2, hi, np.where(c == 1, np.maximum(end, tl + 0.01), t)),
    ]
    c = np.where((c == 2) & (x[:, 0] <= tl), -1, c)
    x[c == -1, 0] = x[c == -1, 1]
    e = np.array([f"c{k}" for k in w], dtype=object)
    e[c == 1] = None
    blank = (np.abs(c - 0.5) > 1) & (rng.random(m) < 0.15) & (p == 0)
    e[blank] = None
    f = 10.0 ** rng.integers(-3, 4)
    x, tl = x * f, tl * f
    if not ((c == -1) | (c == 2)).any() or len({v for v in e if v}) < 2:
        said["skip"] += 1
        continue
    use_tl = rng.random() < 0.5
    if not use_tl:
        tl = np.zeros(m)
    kw = dict(tl=tl) if use_tl else {}
    try:
        t0 = time.perf_counter()
        if p == 0:
            d = [Exponential, Rayleigh][int(rng.integers(2))]
            model = P.fit(x, e, c=c, dist=d, **kw)
        else:
            d = [ExponentialPH, ExponentialAFT][int(rng.integers(2))]
            model = R.fit(x, Z, e, c=c, model=d, **kw)
        dt = time.perf_counter() - t0
    except NoFiniteMaximumError as err:
        said[(p > 0, "refused")] += 1
        continue
    except ValueError as err:
        said[(p > 0, str(err)[:60])] += 1
        continue
    said[(p > 0, model.maximum)] += 1
    times["fit"].append(dt)
    if model.maximum != "verified":
        print(it, p, model.maximum, m, K)
        continue
    assert model.maximum_gap <= 1e-6
    # A separate search of the likelihood, written out here
    causes = model.causes
    pw = 2 if d is Rayleigh else 1
    way = np.array([-1 if v is None else causes.index(v) for v in e])
    a = np.where(c == -1, tl, np.maximum(x[:, 0], tl))
    b = x[:, 1]
    a, b, s = a**pw, b**pw, tl**pw
    Zs = (Z - Z.mean(0)) / sd if p else np.zeros((m, 0))
    S0 = b.max()

    def nll(th):
        th = th.reshape(len(causes), p + 1)
        q = np.exp(np.clip(th[:, :1].T + Zs @ th[:, 1:].T, -700, 300)) / S0
        L = q.sum(1)
        own = np.where(way >= 0, q[np.arange(m), way], L)
        with np.errstate(all="ignore"):
            v = np.where(
                c == 1,
                -L * (a - s),
                np.where(
                    c == 0,
                    np.log(own) - L * (a - s),
                    np.log(own / L)
                    - L * (a - s)
                    + np.log(-np.expm1(-L * (b - a))),
                ),
            )
        J = np.log(np.where(c == 0, pw * b ** (1 - 1 / pw), 1)).sum()
        v = -v.sum() - J
        return v if np.isfinite(v) else 1e300

    best = min(
        minimize(
            nll, rng.normal(0, 2, len(causes) * (p + 1)), method="BFGS"
        ).fun
        for _ in range(4)
    )
    rise = model.neg_ll() - best
    if rise > model.maximum_gap + 1e-6:
        print("HIGHER", it, p, rise)
    if abs(rise) > 1e-3:
        said["search short"] += 1
print(dict(said))
print("fit ms", np.median(times["fit"]) * 1e3)
