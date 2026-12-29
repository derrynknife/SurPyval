"""The definitions of the Lean files on the solved Gompertz, worked out from
their words and held to the package on random rows of every kind:
`gompLogLik` (GompertzStrip), `entryLimit` and the sum of `Row.downCost`, whose
highest value is Lemma 2's ceiling (SolvedGompertzDown).

    PYTHONPATH=. python research/lean/tries/gompertz.py
"""

import warnings

import mpmath as mp
import numpy as np

import surpyval as sp
from surpyval.univariate.parametric.fitters import windowed_gompertz as wg

warnings.simplefilter("ignore")
mp.mp.dps = 50
rng = np.random.default_rng(20261229)
INF = float("inf")
worst, least, counts = {}, {}, {}


def held(name, mine, its, size=1.0):
    off = abs(mine - its) / max(abs(size), abs(its), 1e-300)
    worst[name] = max(worst.get(name, 0.0), float(off))
    counts[name] = counts.get(name, 0) + 1


def above(name, ceiling, value):
    least[name] = min(least.get(name, INF), float(ceiling - value))
    counts[name] = counts.get(name, 0) + 1


def grown(b, y):
    return mp.mpf(y) if b == 0 else mp.expm1(mp.mpf(b) * y) / b


def surv(b, k, y):
    return mp.exp(-k * grown(b, y))


def between(b, k, p, q):
    return surv(b, k, p) - (0 if q == INF else surv(b, k, q))


def lik(rows, b, k):
    """gompLogLik: a row is (kind, x, y, l, r, n)."""
    b, k, total = mp.mpf(b), mp.mpf(k), mp.mpf(0)
    for kind, x, y, l, r, n in rows:
        if kind == "at":
            seen = k * mp.exp(b * x) * surv(b, k, x)
        elif kind == "running":
            seen = between(b, k, x, r)
        elif kind == "by":
            seen = between(b, k, l, x)
        else:
            seen = between(b, k, x, y)
        total += n * (mp.log(seen) - mp.log(between(b, k, l, r)))
    return total


def draw():
    """Rows of every kind in windows of every kind; every third sample is of
    units that failed since their entry or still run."""
    rows, entries = [], (0, 0, 1.5, 3)
    many = int(rng.integers(3, 9))
    only = rng.random() < 1 / 3
    for _ in range(many):
        l = float(rng.choice(entries))
        x = l + round(float(rng.uniform(0.2, 6)), 1)
        y = x + round(float(rng.uniform(0.2, 4)), 1)
        r = INF if only or rng.random() < 0.6 else y + float(rng.integers(3))
        kind = str(
            rng.choice(
                ("running", "by") if only else ("at", "running", "by", "in")
            )
        )
        rows.append((kind, x, y, l, r, int(rng.integers(1, 5))))
    return rows


def data_of(rows):
    code = {"at": 0, "running": 1, "by": -1, "in": 2}
    x = [[a, b] if kind == "in" else a for kind, a, b, *_ in rows]
    if any(kind == "in" for kind, *_ in rows):
        x = [v if isinstance(v, list) else [v, v] for v in x]
    return dict(
        x=x,
        c=[code[row[0]] for row in rows],
        n=[row[5] for row in rows],
        tl=[row[3] for row in rows],
        tr=[row[4] for row in rows],
    )


def last(kind, x, l):
    """aliveAt"""
    return l if kind == "by" else x


def never(rows):
    """entryLimit, the page's R"""
    later = [r for r in rows if last(*r[:2], r[3]) > r[3] and is_known(r)]
    entry = [r for r in rows if r[0] == "by" and r[4] == INF]
    runs = [
        r for r in rows if r[0] == "running" and r[1] > r[3] and r[4] == INF
    ]
    if later or (
        entry and runs and min(r[3] for r in runs) < max(r[3] for r in entry)
    ):
        return -INF
    if not entry:
        return 0.0
    c = max(r[3] for r in entry)
    u = sum(r[5] for r in entry if r[3] == c)
    v = sum(r[5] for r in runs if r[3] == c)
    return u * np.log(u / (u + v)) + (v * np.log(v / (u + v)) if v else 0.0)


def is_known(row):
    """known to have failed: an exact failure, or a range with an end"""
    return row[0] != "running" or row[4] < INF


def fall(rows, B, c):
    """the highest sum of downCost, by a search over the hazard to come"""
    first, later = 0.0, []
    for row in rows:
        kind, x, _, l, r, n = row
        p = last(kind, x, l)
        if p > l and is_known(row):
            d, exact = B * (p - l), kind == "at"
            if exact and d < 1:
                return INF
            first += n * (-d - np.log(-np.expm1(-d)) + exact * np.log(B))
        else:
            later.append((p, l, r, kind, n))
    lam = np.exp(np.linspace(-60, 60, 24001))
    total = np.zeros_like(lam)
    for p, l, r, kind, n in later:
        if kind == "by" and r == INF and l >= c:
            with np.errstate(divide="ignore"):
                total += n * np.log(-np.expm1(-lam * np.exp(-B * (l - c))))
        elif kind == "running" and r == INF and p > l and l <= c:
            total -= lam * n * np.exp(B * (c - l)) * -np.expm1(-B * (p - l))
    return first + float(total.max())


for rep in range(400):
    rows = draw()
    data = sp.SurpyvalData(**data_of(rows))
    R, limit = never(rows), wg._at_entry(wg.rows_from_0(data)).log_likelihood
    if R == -INF or limit == -INF:
        name = "R ruled out, by both"
        counts[name] = counts.get(name, 0) + 1
        assert R == limit, (rows, R, limit)
    else:
        held("R", R, limit)
    B = float(rng.uniform(0.3, 6))
    for c in {row[3] for row in rows}:
        ceiling = fall(rows, B, c)
        for _ in range(5 if ceiling < INF else 0):
            b = -B * float(rng.uniform(1, 2))
            k = float(np.exp(rng.normal() * 3)) * -b
            above("E2 over a shape below -B", ceiling, lik(rows, b, k))
    try:
        model = sp.Gompertz.fit(**data_of(rows), solve=True)
        its = model.log_likelihood_at
    except Exception as error:
        name = "refused: " + str(error)[:70]
        counts[name] = counts.get(name, 0) + 1
        continue
    for _ in range(4):
        b, k = float(rng.normal() * 0.6), float(np.exp(rng.normal() - 1.5))
        held("gompLogLik", lik(rows, b, k), its([b, k]))
    held("gompLogLik at a level hazard", lik(rows, 0, 0.3), its([0.0, 0.3]))
    top = lik(rows, *model.params)
    for _ in range(40):
        b = float(rng.normal() * 2)
        k = float(np.exp(rng.normal() * 2 - 1.5 - 2 * max(b, 0)))
        above("the solved fit over another member", top, lik(rows, b, k))

for name, off in worst.items():
    print(f"{name}: {counts[name]} tries, farthest apart {off:.1e}")
for name, off in least.items():
    print(f"{name}: {counts[name]} tries, least room {off:.1e}")
print({k: v for k, v in counts.items() if k not in worst and k not in least})
