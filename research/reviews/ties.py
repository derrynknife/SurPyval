"""Two failures and one item running, theta held, p free: is the refusal for
one effective age right? The truth by a root finder of its own. Run in a checkout."""
import sys; sys.path.insert(0, ".")
import numpy as np
from collections import Counter
from scipy.optimize import brentq
from surpyval.univariate import _service_proof as service
from surpyval.univariate._service_data import ServiceData
rng = np.random.default_rng([20261226, 22]); seen = Counter()
def aged(gaps, p, theta): gaps = np.asarray(gaps); return float(np.sum(gaps * (1 + (gaps / theta) ** p / (p + 1))))
while sum(seen.values()) < 1500:
    theta = float(rng.choice([1.0, 2.0, 4.0])); one, two = ([float(g) for g in rng.integers(1, 10, rng.integers(1, 6))] for _ in range(2))
    grid = np.geomspace(0.25, 8, 400); f = [np.log(aged(one, p, theta) / aged(two, p, theta)) for p in grid]
    cross = np.flatnonzero(np.diff(np.sign(f)) != 0)
    if len(cross) != 1 or f[cross[0]] == 0: continue
    p = brentq(lambda p: np.log(aged(one, p, theta) / aged(two, p, theta)), grid[cross[0]], grid[cross[0] + 1], xtol=1e-15)
    off = float(rng.choice([-1, 1]) * 10 ** rng.uniform(-7, -0.5)); many = int(rng.integers(1, 6))
    gap = brentq(lambda g: aged([g] * many, p, theta) - aged(one, p, theta) * (1 + off), 1e-3, 200, xtol=1e-15)
    third = [gap] * many; rows = [one, two, third]
    d = ServiceData([sum(r) for r in rows], [np.cumsum(r)[:-1] for r in rows], [0, 0, 1])
    said = service._one_effective_age("a fit", d, "power", {"theta": theta}) is not None
    size = "off by under 1%" if abs(off) < 0.01 else "off by more"
    seen[(size, "should refuse" if off < 0 else "should fit", "refused" if said else "not refused")] += 1
print(service.__file__)
for key, n in sorted(seen.items()): print(n, *key, "" if (key[1] == "should refuse") == (key[2] == "refused") else "<-- WRONG")
