"""Panel fits without misclassification: the end from the crude start, from it
with every rate some times as fast, and from random ones. Arguments: seed,
seconds, shape (back, rec, cav, ill, long)."""

import sys, time, warnings
import numpy as np
from scipy.linalg import expm
from surpyval import PanelMultiState as M
from surpyval.multistate import panel
from surpyval.utils.no_maximum import NoFiniteMaximumError

warnings.simplefilter("ignore")
SHAPES = {
    "back": ("ab", "ba"),
    "rec": ("ab", "ba", "ad", "bd"),
    "cav": ("ab", "ad", "ba", "bc", "bd", "cb", "cd"),
    "ill": ("ab", "ad", "bd"),
    "long": ("ab", "bc", "cd"),
}
seed, secs, shape = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
pairs = SHAPES[shape]
st = sorted(set("".join(pairs)))
K = len(st)
at = {s: k for k, s in enumerate(st)}
froms = sorted({at[a] for a, _ in pairs})
rng = np.random.default_rng([seed, len(shape)])
real = panel._searched
kept = {}


class Stop(Exception):
    pass


def catch(lik, th, *a):
    kept.update(lik=lik, th=np.array(th))
    raise Stop


rows = []
t0 = time.time()
k = -1
FAST = [1, 4, 10, 30, 100]
while time.time() - t0 < secs:
    k += 1
    units = int(rng.choice([5, 12, 30, 60]))
    q = rng.exponential(1, len(pairs)) * rng.choice([0.2, 0.7, 2])
    Q = np.zeros((K, K))
    for (a, b), v in zip(pairs, q):
        Q[at[a], at[b]] = v
    np.fill_diagonal(Q, -Q.sum(1))
    r = []
    for u in range(units):
        s, t = int(rng.choice(froms)), 0.0
        r.append((t, s, u))
        for _ in range(int(rng.integers(1, 7))):
            dt = rng.exponential(1) + 0.02
            p = np.clip(expm(Q * dt)[s], 0, None)
            s = int(rng.choice(K, p=p / p.sum()))
            t += dt
            r.append((t, s, u))
    x, s, i = map(np.array, zip(*r))
    panel._searched = catch
    try:
        M.fit(x, np.array(st)[s], i, transitions=pairs)
    except Stop:
        pass
    except (NoFiniteMaximumError, ValueError):
        continue
    finally:
        panel._searched = real
    lik, th = kept["lik"], kept["th"]
    own = np.random.default_rng([seed, k])
    ends = []
    cost = []
    for c in FAST:
        t = time.time()
        ends.append(lik.fun(real(lik, th + np.log(c))))
        cost.append(time.time() - t)
    rnd = min(
        lik.fun(real(lik, own.normal(0, 2.5, len(pairs)))) for _ in range(4)
    )
    rows.append((*ends, rnd, *cost))
v = np.array(rows)
n = len(FAST)
b = v[:, : n + 1].min(1)
sh = lambda *c: int(np.sum(v[:, list(c)].min(1) > b + 1e-3))
print(
    shape,
    "fits",
    len(v),
    "short: today",
    sh(0),
    {f"+x{c}": sh(0, j) for j, c in enumerate(FAST) if j},
    "+x10,x100",
    sh(0, 2, 4),
    "random4",
    sh(n),
    "worst today",
    np.max(v[:, 0] - b).round(3),
    "ms",
    (1e3 * np.median(v[:, n + 1 :], axis=0)).round(1),
)
