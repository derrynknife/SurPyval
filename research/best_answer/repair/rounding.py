"""The slope in b, its cell bounds at one q, and the value, against 250 digits:
the largest error as a part of what the code allows for it. Seed first."""

import sys

import mpmath as mp
import numpy as np

from surpyval.recurrent.renewal._repair_ceiling import History, Profile

# (ages of e**200 beside gaps of 1 lose 90 digits in u**b - v**b)
mp.mp.dps = 250
np.seterr(all="ignore")
rng = np.random.default_rng([7, int(sys.argv[1])])
worst = {"slope": 0.0, "value": 0.0}
for _ in range(int(sys.argv[2])):
    sizes = rng.integers(2, 12, rng.integers(1, 4))
    item = np.repeat(np.arange(sizes.size), sizes)
    gap = np.exp(rng.normal(0, rng.choice([0.3, 2.0, 6.0]), item.size))
    f = np.r_[item[1:] == item[:-1], False] | (rng.random(item.size) < 0.5)
    kind = str(rng.choice(["i", "ii", "ara"]))
    h = History(gap, f, item, kind, float(rng.choice([1, 2, 3, 50])))
    p = Profile(h)
    th = float(rng.uniform(-20, 0 if kind == "ara" else 20))
    b = float(np.exp(rng.uniform(np.log(0.05), np.log(50))))
    ages, at = p.ends([th])
    # exactly, from the gaps in the history's units
    q, B, J, m1, logs, big = mp.e ** mp.mpf(th), mp.mpf(b), 0, 0, 0, 0
    for r in range(item.size):
        k, d = int(h.position[r]), int(h.degree[r])
        g = [mp.mpf(float(x)) for x in h.gap[r - k : r]]
        v = mp.mpf(0)
        if d:
            v = q**d * sum(g[: k - d + 1])
            v += sum(q**j * g[k - j] for j in range(1, d))
        x = mp.mpf(float(h.gap[r]))
        u = v + x
        part = (u**B - v**B) / B
        J += part
        low = v**B * mp.log(v) if v else mp.mpf(0)
        m1 += (u**B * mp.log(u) - low) / B - part / B
        logs += mp.log(u) if f[r] else 0
    N = int(f.sum())
    slope = logs - N * m1 / J
    value = (B - 1) * logs - N * mp.log(J) + N * mp.log(N) - N
    shape = np.array([b])
    low, high = p.shape_slope(at, at, shape)
    middle, room = (low[0] + high[0]) / 2, (high[0] - low[0]) / 2
    worst["slope"] = max(worst["slope"], float(abs(middle - slope) / room))
    got = p.at(at, shape).value
    room = float(p.error(at, shape, got)[0])
    worst["value"] = max(worst["value"], float(abs(got[0] - value) / room))
print({k: f"{v:.2g}" for k, v in worst.items()})
