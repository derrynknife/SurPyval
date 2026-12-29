"""The ceilings of Theorem 12 as the Lean files have them, beside those that
``windowed_proof`` works out, and beside the likelihood itself.

Random units on ages from 0 to 1. For steep members and for the tail beyond
``h = H``: the package's ceiling of a part is to be at least the likelihood at
members drawn from the part, and each row's bound (i), (ii) and that of the
tail, as Lean has them, is to be at least the row's share there.
"""

import numpy as np

from surpyval.univariate.parametric.fitters import windowed_proof as wp
from surpyval.univariate.parametric.fitters._windowed_laws import (
    LAWS,
    Units,
    shares,
)

rng = np.random.default_rng(20261232)


def units(k):
    out = []
    while len(out) < k:
        l, r = np.sort(rng.uniform(0, 1, 2))
        l = -np.inf if rng.random() < 0.25 else l
        r = np.inf if rng.random() < 0.25 else r
        a, b = max(l, 0.0), min(r, 1.0)
        p, q = np.sort(rng.uniform(a, b, 2))
        kind = rng.integers(4)
        if kind == 0:
            q = p
            if np.isfinite(l) and rng.random() < 0.3:
                p = q = l
        elif kind == 1 and np.isinf(r):
            q = np.inf
        elif kind == 2 and np.isinf(l):
            p = -np.inf
        out.append((p, q, l, r, float(rng.integers(1, 4)), kind == 0))
    p, q, l, r, n, e = map(np.array, zip(*out))
    return p, q, l, r, n, e


def built(k):
    p, q, l, r, n, e = units(k)
    fields = dict(p=p, q=q, l=l, r=r, n=n, exact=e.astype(bool))
    with np.errstate(invalid="ignore"):
        fields.update(
            across=np.where(e, 0.0, q - p),
            window=r - l,
            late=np.where(np.isinf(p), np.inf, p - l),
            early=np.where(np.isinf(q), np.inf, r - q),
        )
    return Units(**{f: fields[f] for f in Units._fields})


if __name__ == "__main__":
    print(Units._fields)
    names = [x for x in ("normal", "logistic", "smallest") if x in LAWS]
    seen = low = rows = off = 0
    tails = tail_low = 0
    for t in range(600):
        law = LAWS[names[t % 3]]
        u = built(int(rng.integers(2, 7)))
        A = float(2.0 ** rng.uniform(1, 6))
        prob = wp._Problem(law, u, 2.0)
        m1 = rng.uniform(-0.5, 1.2)
        m2 = m1 + 2.0 ** rng.uniform(-7, -1)
        with np.errstate(all="ignore"):
            top = wp._steep_cells(prob, A, np.array([[m1, m2]]), True)[0]
        for _ in range(12):
            a, m = A * rng.uniform(1, 2), rng.uniform(m1, m2)
            with np.errstate(all="ignore"):
                s = shares(law, u, np.array([a]), np.array([-a * m])).value[0]
            seen += 1
            low += not s @ u.n <= top + 1e-9 * (1 + abs(top))
            c = np.maximum(u.l, m2)
            above = np.isfinite(u.p) & (u.p > c)
            for i in np.flatnonzero(above):
                D = u.p[i] - c[i]
                z = lambda y: A * (y - m2)
                if u.exact[i]:
                    w = c[i] + D / 2
                    b = np.log(2 / D) - float(
                        law.log_density(np.array(z(w)))
                        - law.log_density(np.array(z(u.p[i])))
                    )
                else:
                    b = -float(
                        law.log_above(np.array(z(c[i])))
                        - law.log_above(np.array(z(u.p[i])))
                    )
                rows += 1
                off += not s[i] <= b + 1e-9 * (1 + abs(b))
        if law.name != "logistic":
            H = float(2.0 ** rng.uniform(1, 7))
            with np.errstate(all="ignore"):
                ceil = wp._far_tail(prob, A, H)
            if np.isfinite(ceil):
                for _ in range(12):
                    h = H * (1 + rng.exponential())
                    a = A * rng.uniform(0.05, 1)
                    b = h / a if law.name == "normal" else np.log(h / a)
                    if b < prob.up:
                        continue
                    with np.errstate(all="ignore"):
                        s = shares(law, u, np.array([a]), np.array([b]))
                    v = float(s.value[0] @ u.n)
                    if np.isfinite(v):
                        tails += 1
                        tail_low += not v <= ceil + 1e-9 * (1 + abs(ceil))
    print("steep members", seen, "above the package's ceiling", low)
    print("rows above the mode", rows, "above Lean's (i) or (ii)", off)
    print("members beyond H", tails, "above the package's ceiling", tail_low)
