import sys, numpy as np, time, warnings

warnings.simplefilter("ignore")
from surpyval.recurrent import *
from surpyval.recurrent.renewal._repair_proof import check_fit

rng = np.random.default_rng([10, int(sys.argv[1])])
t0 = time.time()
cnt = {}
T = []
big = len(sys.argv) > 2
while time.time() - t0 < 55:
    k = rng.integers(3, 8) if not big else 15
    x = []
    c = []
    it = []
    z = []
    zz = rng.normal(size=k)
    for i in range(k):
        a = rng.integers(2, 7)
        t = np.cumsum(
            rng.weibull(rng.uniform(1, 2.5), a) * 3 * np.exp(-0.3 * zz[i])
        )
        x += t.tolist()
        c += [0] * (a - 1) + [int(rng.random() < 0.7)]
        it += [i] * a
        z += [zz[i]] * a
    for F, kw, name in [
        (ProportionalIntensityRenewal, {}, "i"),
        (ProportionalIntensityRenewal, dict(kijima="ii"), "ii"),
        (ProportionalIntensityARA, dict(m=2), "ara"),
    ]:
        try:
            M = F.fit(x, z, it, c, **kw)
        except ValueError as e:
            cnt[name, "refused/err"] = cnt.get((name, "refused/err"), 0) + 1
            continue
        t = time.perf_counter()
        r = check_fit(M)
        dt = time.perf_counter() - t
        T.append((name, dt))
        w = (
            "proven"
            if r[1] is not None
            else ("higher" if r[2] is not None else "open")
        )
        cnt[name, w] = cnt.get((name, w), 0) + 1
        if w != "proven":
            print(
                name,
                w,
                M.maximum,
                M.params,
                r[1:],
                round(dt, 2),
                len(x),
                M.log_likelihood,
                flush=True,
            )
print(cnt)
for n in sorted({t[0] for t in T}):
    a = [t[1] for t in T if t[0] == n]
    print(n, len(a), "median %.2f max %.2f" % (np.median(a), max(a)))
