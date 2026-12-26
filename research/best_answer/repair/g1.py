"""G1 plain: refusals and proofs against a direct search"""

import sys, numpy as np, time, warnings

warnings.simplefilter("ignore")
from scipy.optimize import minimize
from surpyval import *
from surpyval.recurrent import GeneralizedOneRenewal as G

rng = np.random.default_rng([6, int(sys.argv[1])])
cnt = {}
t0 = time.time()


def nll(d, j, f, dist, size):
    y = np.log(d)

    def fun(t):
        a, lb, g = np.clip(t, -size, size)
        b = np.exp(np.clip(lb, -size / 4, size / 4))
        if dist is Rayleigh:
            b = 2.0
        if dist is Exponential:
            b = 1.0
        z = a + b * (y - y.mean()) + g * j
        with np.errstate(all="ignore"):
            if dist in (Weibull, Rayleigh, Exponential):
                v = np.where(f, np.log(b) + z - np.exp(z), -np.exp(z))
            elif dist is LogLogistic:
                v = np.where(
                    f,
                    np.log(b) + z - 2 * np.logaddexp(0, z),
                    -np.logaddexp(0, z),
                )
            else:
                from scipy.special import log_ndtr

                v = np.where(
                    f,
                    np.log(b) - z * z / 2 - 0.5 * np.log(2 * np.pi),
                    log_ndtr(-z),
                )
        r = -np.sum(v - np.where(f, y, 0))
        return r if np.isfinite(r) else 1e10

    best = np.inf
    for s in ([0, 0, 0], [-1, 1, 0.3], [0, 1, -0.5]):
        x = np.array(s, float)
        for _ in range(3):
            r = minimize(
                fun,
                x,
                method="Nelder-Mead",
                options=dict(xatol=1e-8, fatol=1e-11, maxiter=3000),
            )
            x = r.x
        best = min(best, r.fun)
    return best


while time.time() - t0 < 40:
    k = rng.integers(1, 5)
    gap = []
    f = []
    it = []
    jj = []
    for i in range(k):
        a = rng.integers(1, 5)
        g = rng.weibull(1.5, a) * 3 * rng.choice([0.7, 1, 1.3]) ** np.arange(a)
        if rng.random() < 0.6:
            g = np.ceil(g)
        gap += g.tolist()
        f += [1] * (a - 1) + [int(rng.random() < 0.4)]
        it += [i] * a
        jj += range(a)
    gap, f, it, jj = map(np.array, (gap, f, it, jj))
    f = f == 1
    x = np.concatenate([np.cumsum(gap[it == i]) for i in range(k)])
    for dist in (Weibull, LogNormal, LogLogistic, Rayleigh, Exponential):
        key = dist.name
        try:
            m = G.fit(x, it, (~f).astype(int), dist=dist)
        except ValueError as e:
            s = type(e).__name__
            if s != "NoFiniteMaximumError" or "single best" in str(e):
                cnt[key, "other"] = cnt.get((key, "other"), 0) + 1
                continue
            why = "runs" if "runs off" in str(e) else "tight"
            cnt[key, why] = cnt.get((key, why), 0) + 1
            near = -nll(gap, jj, f, dist, 10)
            far = -nll(gap, jj, f, dist, 30)
            if not far > near + 1e-7:
                print(
                    "REFUSED?",
                    key,
                    why,
                    near,
                    far,
                    gap.tolist(),
                    f.tolist(),
                    it.tolist(),
                )
            continue
        cnt[key, m.maximum] = cnt.get((key, m.maximum), 0) + 1
        b = -nll(gap, jj, f, dist, 30)
        if b > -m.neg_ll() + 2e-6:
            print(
                "HIGHER",
                key,
                m.maximum,
                b,
                -m.neg_ll(),
                gap.tolist(),
                f.tolist(),
                it.tolist(),
            )
print(cnt)
