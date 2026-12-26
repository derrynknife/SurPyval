"""Looks for samples of a gamma (g) or Wiener (w) process with one stress whose
likelihood has two peaks: small random samples, 45 seconds. The two best found
are in tests/degradation/test_process_maximum.py."""

import sys, numpy as np, warnings, time

warnings.simplefilter("ignore")
from surpyval.degradation import _process_proof as pp

C = {"g": pp.Gamma, "w": pp.Wiener}[sys.argv[1]]
rng = np.random.default_rng(5)
best = (0,)
t0 = time.time()
G = np.linspace(-12, 12, 481)[:, None]
while time.time() - t0 < 45:
    n = rng.integers(3, 8)
    Z = rng.integers(0, 6, n).astype(float)
    if np.ptp(Z) == 0:
        continue
    dt = rng.choice([1.0, 2.0, 5.0, 10.0], n)
    dy = np.round(np.exp(rng.normal(0, 2, n)), 1) + 0.1
    s = ((Z - Z.mean()) / Z.std())[:, None]
    L = C(dt, dy, s)
    with np.errstate(all="ignore"):
        if C is pp.Wiener:
            u, _, h, *_ = L._parts(G)
            v = u + L.n * np.log(-np.expm1(-h))
        else:
            _, _, D, _, _, _, M = L._entropy(G)
            lp = L._log_k(G, M)
            k = L._best_K(lp, D, 1e-6)
            v = np.exp(k) * D + pp._rho(np.exp(k[:, None] + lp)) @ L.count
    mins = np.flatnonzero((v[1:-1] < v[:-2]) & (v[1:-1] < v[2:])) + 1
    if len(mins) > 1:
        m = np.sort(v[mins])
        hump = min(v[mins[0] : mins[-1] + 1].max() - m[1], 5)
        # want start (0) to fall in wrong one
        d = pp.descend(L, np.zeros(1))
        gap = L.value(d)[0] - v.min()
        score = hump if gap < 1e-3 else 10 * min(hump, 1) + gap
        if score > best[0]:
            best = (score,)
            print(
                "%.2f hump %.2f second %.2f startgap %.2f"
                % (score, hump, m[1] - m[0], gap),
                Z.tolist(),
                dt.tolist(),
                dy.tolist(),
                G[mins, 0],
                flush=True,
            )
