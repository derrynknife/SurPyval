import sys, numpy as np, time, warnings

warnings.simplefilter("ignore")
from surpyval.recurrent import *
from surpyval.recurrent.renewal._ari_proof import *

rng = np.random.default_rng([9, int(sys.argv[1])])
t0 = time.time()
cnt = {}
T = []
while time.time() - t0 < 50:
    k = rng.integers(2, 6)
    x = []
    c = []
    it = []
    z = []
    zz = rng.normal(size=k)
    for i in range(k):
        a = rng.integers(1, 6)
        t = np.cumsum(rng.weibull(rng.uniform(0.6, 3), a) * 3)
        x += t.tolist()
        c += [0] * (a - 1) + [int(rng.random() < 0.6)]
        it += [i] * a
        z += [zz[i]] * a
    for F, args, kw, name in [
        (ARI, (x, it, c), {}, "crow"),
        (ARI, (x, it, c), dict(m=np.inf), "crow inf"),
        (ARI, (x, it, c), dict(baseline=CoxLewis, m=2), "cox"),
        (
            ProportionalIntensityARI,
            (x, [i % 2 for i in it], it, c),
            {},
            "crow grp",
        ),
        (ProportionalIntensityARI, (x, z, it, c), {}, "crow z"),
    ]:
        if name != "cox" and rng.random() < 0.6:
            continue
        try:
            M = F.fit(*args, **kw)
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
                M.params if hasattr(M, "coeffs") else (M.rho, M.model.params),
                r,
                round(dt, 2),
                len(x),
                M.log_likelihood,
                flush=True,
            )
print(cnt)
for n in sorted({t[0] for t in T}):
    a = [t[1] for t in T if t[0] == n]
    print(n, len(a), "median %.2f max %.2f" % (np.median(a), max(a)))
