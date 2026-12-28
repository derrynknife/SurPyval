import numpy as np, mpmath as mp
from surpyval import CoxPH

mp.mp.dps = 40
rng = np.random.default_rng(20270205)
for n, p in ((60, 2), (300, 1), (300, 3)):
    Z = np.round(rng.normal(size=(n, p)), 6)
    b = np.full(p, 0.5)
    x = np.ceil(rng.exponential(np.exp(-Z @ b)) * 8)
    m = CoxPH.fit(x, Z, tie_method="exact")
    jac = m.jac
    beta = np.asarray(m.beta, float)
    s, I = jac(beta)
    B = [mp.mpf(float(v)) for v in beta]
    e = [
        mp.exp(sum(B[k] * mp.mpf(float(Z[i, k])) for k in range(p)))
        for i in range(n)
    ]
    tot = [mp.mpf(0)] * p
    h = mp.mpf("0.06")
    grid = [mp.exp(h * k) for k in range(-1200, 90)]
    for t in np.unique(x):
        D = np.flatnonzero(x == t)
        R = np.flatnonzero(x > t)
        if R.size == 0:
            continue
        W = sum(e[i] for i in R)
        mean = [
            sum(e[i] * mp.mpf(float(Z[i, k])) for i in R) / W for k in range(p)
        ]
        L = mp.mpf(0)
        q = [mp.mpf(0)] * len(D)
        for u in grid:
            f = u * mp.exp(-u)
            qs = []
            for i in D:
                c = e[i] / W * u
                em = -mp.expm1(-c)
                f *= em
                qs.append(c * mp.exp(-c) / em)
            L += f
            for j, v in enumerate(qs):
                q[j] += f * v
        for k in range(p):
            tot[k] += sum(
                q[j] / L * (mp.mpf(float(Z[i, k])) - mean[k])
                for j, i in enumerate(D)
            )
    d = np.array([float(-tot[k] - mp.mpf(float(s[k]))) for k in range(p)])
    se = np.linalg.inv(np.linalg.cholesky(I))
    print(
        n,
        p,
        m.maximum,
        "off in SE",
        np.linalg.norm(se @ d),
        "allowed",
        1e-5 / 8 / p,
        flush=True,
    )
