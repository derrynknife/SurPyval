"""Step 4: small samples of a mixture cure regression with a covariate that is
a number, searched for two peaks. Usage: two_peaks.py LAW LIFE SEED SECONDS
(LIFE 1: the covariate acts on the life too)."""
import sys
import time
import numpy as np
from own import loglik, sample, search

law, life, seed, seconds = sys.argv[1], *map(int, sys.argv[2:5])
rng = np.random.default_rng([seed, life, len(law)])
end, tried, found = time.time() + seconds, 0, 0


def peak(d, p):
    """Whether p is a strict peak inside: slope 0, curved down all ways."""
    h = 1e-4 * (1 + np.abs(p))
    k = len(p)
    g, H = np.zeros(k), np.zeros((k, k))
    f0 = loglik(d, p)
    E = np.diag(h)
    for i in range(k):
        a, b = loglik(d, p + E[i]), loglik(d, p - E[i])
        g[i] = (a - b) / 2
        for j in range(i):
            H[i, j] = H[j, i] = (
                loglik(d, p + E[i] + E[j]) - loglik(d, p + E[i] - E[j])
                - loglik(d, p - E[i] + E[j]) + loglik(d, p - E[i] - E[j])) / 4
        H[i, i] = a - 2 * f0 + b
    if not np.all(np.isfinite(H)):
        return False
    w = np.linalg.eigvalsh(H / np.outer(h, h))
    return w[-1] < -1e-3 and np.abs(g / h).max() < 1e-2 and np.abs(p).max() < 12


while time.time() < end:
    d = sample(rng, "mix", law, 10, continuous=True, on_life=bool(life))
    e = d["kind"] == "o"
    if e.sum() < 3 or e.all():
        continue
    tried += 1
    stops = [s for s in search(d, seed=tried, count=6)]
    inside = [s for s in stops if np.abs(s[1]).max() < 12]
    values = []
    for v, p in inside:
        if all(abs(v - u) > 1e-3 for u, _ in values) and peak(d, p):
            values.append((v, p))
    if len(values) > 1:
        found += 1
        print(law, life, "sample", tried, "best stop anywhere",
              round(stops[0][0], 6))
        print("  x", d["x"].tolist(), "\n  running",
              (~e).astype(int).tolist(), "\n  Z", d["Zs"][:, 0].tolist())
        for v, p in values:
            print("  peak", round(v, 6), np.round(p, 5).tolist(), flush=True)
print(law, life, "tried", tried, "with two peaks", found)
