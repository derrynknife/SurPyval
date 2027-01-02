"""How often the search stopped below the higher peak: the fit's own better point, by how much."""

import sys, numpy as np, time, warnings

warnings.simplefilter("ignore")
from surpyval.recurrent import *
import surpyval.recurrent.renewal.fit_mixin as fm
from surpyval.utils.no_maximum import NoFiniteMaximumError

o = fm.RenewalFitMixin._prove_maximum
log = []


def pm(self, neg_ll, params, bounds, n):
    v = float(neg_ll(params))
    t = time.perf_counter()
    r = o(self, neg_ll, params, bounds, n)
    log.append(
        (
            v - float(neg_ll(r[0])),
            float(params[0]),
            float(r[0][0]),
            time.perf_counter() - t,
        )
    )
    return r


fm.RenewalFitMixin._prove_maximum = pm
seed = int(sys.argv[1])
kindz = sys.argv[2]
rng = np.random.default_rng([11, seed])
t0 = time.time()
st = {}
while time.time() - t0 < 50:
    if kindz == "small":
        k = rng.integers(1, 5)
        A = (2, 7)
    else:
        k = rng.integers(8, 20)
        A = (2, 8)
    x = []
    c = []
    it = []
    z = []
    b = rng.uniform(0.6, 3)
    q = rng.choice([0, 0.3, 1, 1.5])
    zz = rng.normal(size=k)
    for i in range(k):
        v = t = 0.0
        a = rng.integers(*A)
        for j in range(a):
            g = (v**b - np.log(rng.uniform())) ** (1 / b) - v
            t += g
            v += q * g
            x.append(t)
            it.append(i)
            z.append(zz[i])
            c.append(0)
        if rng.random() < 0.6:
            c[-1] = 1
    for F, args, kw, name in [
        (GeneralizedRenewal, (x, it, c), {}, "KI"),
        (GeneralizedRenewal, (x, it, c), dict(kijima="ii"), "KII"),
        (ARA, (x, it, c), dict(m=2), "ARA2"),
        (ProportionalIntensityARA, (x, z, it, c), dict(m=2), "ARA2 z"),
        (ProportionalIntensityRenewal, (x, z, it, c), {}, "KI z"),
    ]:
        s = st.setdefault(
            name, dict(n=0, refused=0, other=0, lower=0, by=[], states={})
        )
        log.clear()
        try:
            M = F.fit(*args, **kw)
        except ValueError as e:
            s[
                "refused" if isinstance(e, NoFiniteMaximumError) else "other"
            ] += 1
            continue
        s["n"] += 1
        s["states"][M.maximum] = s["states"].get(M.maximum, 0) + 1
        if log and log[0][0] > 1e-6:
            s["lower"] += 1
            s["by"].append(tuple(float("%.3g" % u) for u in log[0]))
for n, s in st.items():
    print(kindz, n, s)
