"""How many peaks a panel likelihood has: a fit against searches from
elsewhere. Arguments: seed, seconds, shape."""

import sys, time, warnings, collections
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from surpyval import PanelMultiState as M
from surpyval.utils.no_maximum import NoFiniteMaximumError

warnings.simplefilter("ignore")
SHAPES = {
    "back": ("ab", "ba"),
    "chain": ("ab", "bd"),
    "ill": ("ab", "ad", "bd"),
    "rec": ("ab", "ba", "ad", "bd"),
    "long": ("ab", "bc", "cd"),
    "cav": ("ab", "ad", "ba", "bc", "bd", "cb", "cd"),
}
seed, secs, shape = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
pairs = SHAPES[shape]
st = sorted(set("".join(pairs)))
K = len(st)
at = {s: k for k, s in enumerate(st)}
froms = sorted({at[a] for a, _ in pairs})
rng = np.random.default_rng([seed, len(shape)])
said = collections.Counter()
t0 = time.time()
it = -1
while time.time() - t0 < secs:
    it += 1
    units = int(rng.choice([4, 8, 15, 30]))
    q = rng.exponential(1, len(pairs)) * rng.choice([0.3, 1, 3])
    Q = np.zeros((K, K))
    for (a, b), v in zip(pairs, q):
        Q[at[a], at[b]] = v
    np.fill_diagonal(Q, -Q.sum(1))
    rows = []
    equal = rng.random() < 0.3
    for u in range(units):
        s, t = int(rng.choice(froms)), 0.0
        rows.append((t, s, u))
        for _ in range(int(rng.integers(1, 7))):
            dt = (
                0.5
                if equal
                else rng.exponential(1) * rng.choice([0.2, 1, 3]) + 0.01
            )
            p = np.clip(expm(Q * dt)[s], 0, None)
            s = int(rng.choice(K, p=p / p.sum()))
            t += dt
            rows.append((t, s, u))
    x, s, i = map(np.array, zip(*rows))
    lab = np.array(st)[s]
    try:
        m = M.fit(x, lab, i, transitions=pairs)
    except NoFiniteMaximumError:
        said["refused"] += 1
        continue
    lik = m._likelihood()
    own = np.random.default_rng([seed, it])
    tops = [m.neg_ll()]
    for _ in range(8):
        r = minimize(
            lik.fun, own.normal(0, 2.5, len(pairs)), jac=lik.jac, method="BFGS"
        )
        if np.abs(lik.jac(r.x)).max() < 1e-4:
            tops.append(r.fun)
    best = min(tops)
    said["fits"] += 1
    said[m.maximum] += 1
    if m.neg_ll() - best > 1e-5:
        said["beaten"] += 1
        print(
            "BEATEN",
            it,
            units,
            m.maximum,
            m.neg_ll() - best,
            m._theta.round(2),
        )
    if max(tops) - best > 1e-4:
        said["another peak or flat"] += 1
print(shape, dict(said))
