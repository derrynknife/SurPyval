"""regressions with one group covariate, vs a direct search"""

import sys, numpy as np, time, warnings

warnings.simplefilter("ignore")
from surpyval.recurrent import *
from surpyval.recurrent.renewal._repair_ceiling import *
from surpyval.recurrent.renewal._repair_proof import check_fit

rng = np.random.default_rng([8, int(sys.argv[1])])
cnt = {}
T = []


def direct(gap, f, item, z, kind, m):
    # separate scales by group: grid in (q,b)
    qs = (
        np.linspace(0, 1, 801)
        if kind == "ara"
        else np.r_[0, np.geomspace(1e-5, 1e12, 1200)]
    )
    b = np.geomspace(0.02, 300, 700)[:, None]
    n = len(gap)
    out = -np.inf
    for q in qs:
        v = np.zeros(n)
        hist = []
        for r in range(n):
            if r == 0 or item[r] != item[r - 1]:
                hist = []
            p = len(hist)
            if p:
                if kind == "i":
                    v[r] = q * sum(hist)
                elif kind == "ii":
                    v[r] = q * (v[r - 1] + hist[-1])
                else:
                    Tt = np.cumsum(hist)
                    rho = 1 - q
                    v[r] = Tt[-1] - rho * sum(
                        (1 - rho) ** j * Tt[p - 1 - j]
                        for j in range(int(min(m, p)))
                    )
            hist.append(gap[r])
        tot = 0
        for g in np.unique(z):
            k = z == g
            u = (v + gap)[k]
            M = u.max()
            N = f[k].sum()
            if not N:
                continue
            with np.errstate(all="ignore"):
                de = np.log1p(gap[k] / v[k])
                J = (u / M) ** b * -np.expm1(-b * de) / b
                tot = (
                    tot
                    + (b[:, 0] - 1) * np.log(u[f[k]] / M).sum()
                    - N * np.log(J.sum(1))
                    - N * np.log(M)
                    + N * np.log(N)
                    - N
                )
        out = max(out, np.nanmax(tot))
    return out


t0 = time.time()
while time.time() - t0 < 45:
    k = rng.integers(2, 6)
    gap = []
    f = []
    item = []
    z = []
    for i in range(k):
        a = rng.integers(1, 6)
        g = rng.weibull(rng.uniform(0.6, 3), a) * 3
        gap += g.tolist()
        f += [True] * (a - 1) + [bool(rng.random() < 0.4)]
        item += [i] * a
        z += [i % 2] * a
    gap, f, item, z = map(np.array, (gap, f, item, z))
    x = np.concatenate([np.cumsum(gap[item == i]) for i in range(k)])
    for F, kw, kind, m in [
        (ProportionalIntensityRenewal, {}, "i", 1),
        (ProportionalIntensityRenewal, dict(kijima="ii"), "ii", 1),
        (ProportionalIntensityARA, dict(m=2), "ara", 2),
    ]:
        try:
            M = F.fit(x, z, item, (~f).astype(int), **kw)
        except ValueError as e:
            w = (
                ("none: " + str(e)[60:120])
                if "NoFinite" in type(e).__name__
                else "other"
            )
            if "covariate" in str(e):
                w = "separated"
            elif "q runs off" in str(e):
                w = "q off"
            elif "same age" in str(e):
                w = "one age"
            cnt[kind, w] = cnt.get((kind, w), 0) + 1
            continue
        cnt[kind, M.maximum] = cnt.get((kind, M.maximum), 0) + 1
        d = direct(gap, f, item, z, kind, m)
        if M.maximum == "verified" and d > M.log_likelihood + 1e-6:
            print(
                "BAD",
                kind,
                d,
                M.log_likelihood,
                gap.tolist(),
                f.tolist(),
                item.tolist(),
            )
        if M.maximum != "verified":
            print(
                kind,
                M.maximum,
                len(gap),
                d - M.log_likelihood,
                M.params,
                check_fit(M)[0].exists,
            )
print(cnt)
