"""cells against a dense direct search, and times"""

import sys, numpy as np, time
from surpyval.recurrent.renewal._repair_ceiling import *

rng = np.random.default_rng([5, int(sys.argv[1])])


def direct(gap, f, item, kind, m, b_fixed=None):
    n = len(gap)
    qs = (
        np.linspace(0, 1, 1201)
        if kind == "ara"
        else np.r_[0, np.geomspace(1e-5, 1e12, 2000)]
    )
    out = -np.inf
    lb = (
        np.linspace(np.log(0.02), np.log(300), 900)
        if b_fixed is None
        else np.array([np.log(b_fixed)])
    )
    b = np.exp(lb)[:, None]
    N = f.sum()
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
                    T = np.cumsum(hist)
                    rho = 1 - q
                    a = 0
                    v[r] = T[-1] - rho * sum(
                        (1 - rho) ** j * T[p - 1 - j]
                        for j in range(int(min(m, p)))
                    )
            hist.append(gap[r])
        u = v + gap
        M = u.max()
        with np.errstate(all="ignore"):
            de = np.where(v > 0, np.log1p(gap / np.where(v > 0, v, 1)), np.inf)
            J = (
                np.exp(b * np.log(u / M))
                * np.where(np.isinf(de), 1, -np.expm1(-b * de))
                / b
            )
            P = (
                (b[:, 0] - 1) * np.log(u[f] / M).sum()
                - N * np.log(J.sum(1))
                - N * np.log(M)
                + N * np.log(N)
                - N
            )
        out = max(out, np.nanmax(P))
    return out


T = []
bad = 0
hist = {}
t00 = time.time()
while time.time() - t00 < 45:
    k = rng.integers(1, 5)
    gap = []
    f = []
    item = []
    integer = rng.random() < 0.3
    for i in range(k):
        a = rng.integers(1, 7)
        g = rng.weibull(rng.uniform(0.6, 3), a) * 3
        gap += np.ceil(g).tolist() if integer else g.tolist()
        f += [True] * (a - 1) + [bool(rng.random() < 0.4)]
        item += [i] * a
    gap = np.array(gap)
    f = np.array(f)
    item = np.array(item)
    if f.sum() < 2:
        continue
    for kind, m in [
        ("i", 1),
        ("ii", np.inf),
        ("ara", 1),
        ("ara", 2),
        ("ara", np.inf),
    ]:
        h = History(gap, f, item, kind, m)
        if h.position[h.f.nonzero()[0]].max() == 0 and h.position.max() == 0:
            continue
        key = (kind, m)
        one = one_age_at(h, 1 if kind == "ara" else np.inf)
        if (gap == 0).any() or one is not None:
            hist[key, "one age"] = hist.get((key, "one age"), 0) + 1
            continue
        fixed = 2.0 if rng.random() < 0.2 else None
        p = Profile(h, fixed)
        t = time.perf_counter()
        if kind == "ara":
            top = 0.0
            tail = -np.inf
            res = "closed"
        else:
            lim = limit_law(h)
            if lim is None:
                hist[key, "no limit"] = hist.get((key, "no limit"), 0) + 1
                continue
            if fixed:
                continue
            quick = p.best_at(np.linspace(-3, 3, 13))[0].max()
            res = "?"
            top = None
            for s in (
                _TOPS
                if False
                else (
                    3.0,
                    5.0,
                    8.0,
                    14.0,
                    25.0,
                    45.0,
                    80.0,
                    150.0,
                    300.0,
                    600.0,
                )
            ):
                tail = tail_ceiling(h, lim, s)
                if tail <= quick:
                    res = "below"
                    top = s
                    break
            else:
                for s in (
                    3.0,
                    5.0,
                    8.0,
                    14.0,
                    25.0,
                    45.0,
                    80.0,
                    150.0,
                    300.0,
                    600.0,
                ):
                    w = tail_way(h, lim, s)
                    if w:
                        res = w
                        top = s
                        break
            if top is None:
                hist[key, "unknown"] = hist.get((key, "unknown"), 0) + 1
                continue
        c = ceiling(p, top, -np.inf)
        dt = time.perf_counter() - t
        T.append((dt, len(gap), c.cells))
        hist[key, res] = hist.get((key, res), 0) + 1
        if res == "up":
            hist[key, "up, none"] = hist.get((key, "up, none"), 0) + (
                c.top < lim.value
            )
        d = direct(gap, f, item, kind, m, fixed)
        if not np.isfinite(c.top):
            hist[key, "open"] = hist.get((key, "open"), 0) + 1
            print(
                "open",
                kind,
                m,
                res,
                c,
                gap.tolist(),
                f.tolist(),
                item.tolist(),
            )
        hi = max(
            c.top + h.shift * 0 - h.shift,
            (lim.value - h.shift) if res == "up" else -np.inf,
        )
        if (
            d > hi + 1e-9
            or c.best > c.top + 1e-12
            or (res != "up" and c.best - h.shift < d - 1e-6)
        ):
            bad += 1
            print(
                "BAD",
                kind,
                m,
                fixed,
                res,
                d,
                c.best - h.shift,
                c.top - h.shift,
                c,
                gap.tolist(),
                f.tolist(),
                item.tolist(),
            )
print(
    hist,
    "bad",
    bad,
    "n",
    len(T),
    "ms",
    np.median([t[0] for t in T]) * 1e3,
    np.max([t[0] for t in T]) * 1e3,
    "cells",
    np.median([t[2] for t in T]),
    max(t[2] for t in T),
)
