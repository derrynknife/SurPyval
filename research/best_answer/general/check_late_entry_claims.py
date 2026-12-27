"""Members at random, against each claim for late entry."""

import numpy as np
from surpyval.univariate.regression.additive_hazards import _shape_ceiling as C

worst = {}
seen = {}


def note(k, slack):
    worst[k] = min(worst.get(k, np.inf), slack)
    seen[k] = seen.get(k, 0) + 1


def base(kind, s, x, e):
    """h0, H0(x), H0(e) with a scale of 1"""
    if kind == "W":
        return s * x ** (s - 1), x**s, np.where(e > 0, e**s, 0.0)
    return np.exp(s * x), np.expm1(s * x) / s, np.expm1(s * e) / s


for seed in range(3000):
    r = np.random.default_rng([101, seed])
    n = int(r.integers(4, 12))
    x = r.uniform(0.3, 3, n)
    e = x * r.uniform(0, 0.98, n) * (r.random(n) < 0.8)
    Z = r.choice([-1.0, 0, 1, 0.5], n)
    f = r.random(n) < 0.6
    w = r.integers(1, 4, n) * 1.0
    if not f.any():
        continue
    R = C.Rows(x, f, w, Z[:, None])
    D = x - e
    late = C.late_balances(R)
    early = C.early_balances(R)
    first = C.early_balances(R, last=False)
    for kind in "WG":
        for _ in range(6):
            s = (
                np.exp(r.uniform(-3, 3.5))
                if kind == "W"
                else r.normal() * r.choice([1, 10])
            )
            if abs(s) < 1e-6:
                continue
            a, Bx, Be = base(kind, s, x, e)
            t = np.exp(r.normal() * 3 - np.log(np.max(Bx)))
            # limits of the package: h(x), H(x), H(e) >= 0
            low = -t * np.minimum(
                np.minimum(a, Bx / x),
                np.where(e > 0, Be / np.where(e > 0, e, 1), np.inf),
            )
            lo = max([low[i] / Z[i] for i in range(n) if Z[i] > 0], default=-5)
            hi = min([low[i] / Z[i] for i in range(n) if Z[i] < 0], default=5)
            if lo > hi:
                continue
            b = r.choice([lo, hi, r.uniform(lo, hi)])
            h = t * a + b * Z
            G = t * (Bx - Be) + D * b * Z
            note("G>=0 " + kind, np.min(G / (t * (Bx - Be))) + 1e-9)
            with np.errstate(all="ignore"):
                L = np.sum(w[f] * np.log(np.maximum(h[f], 0))) - np.sum(w * G)
            if not np.isfinite(L):
                continue
            up = (kind == "W" and s >= 1) or (kind == "G" and s > 0)

            def shares(own, B):
                al = [i for i in np.flatnonzero(f) if i not in own]
                th = {i: 0.5 if i in B.units else 1.0 for i in al}
                least = min(
                    w[i] * (0.5 if th.get(i) == 0.5 else 1) * D[i] / float(v)
                    for i, v in zip(B.units, B.weights)
                )
                return al, th, least

            if up:
                for B in late:
                    k = B.units[0]
                    J = [q for q in early if max(x[q.units]) < x[k]]
                    if not J:
                        continue
                    al, th, least = shares({q.units[0] for q in J}, B)
                    N = w[f].sum()
                    if kind == "W":
                        Rr = sum(
                            w[q.units[0]] * np.log(x[k] / max(x[q.units]))
                            for q in J
                        )
                        kap = least / D[k] * (1 - (e[k] / x[k]) ** s)
                        top = (
                            sum(
                                w[q.units[0]]
                                * np.log(
                                    sum(
                                        float(v) / x[i]
                                        for i, v in zip(q.units, q.weights)
                                    )
                                )
                                for q in J
                            )
                            - Rr * s
                        )
                        U = s
                    else:
                        Rr = sum(
                            w[q.units[0]] * (x[k] - max(x[q.units])) for q in J
                        )
                        kap = least / D[k] * -np.expm1(-s * D[k])
                        top = (
                            sum(
                                w[q.units[0]]
                                * np.log(
                                    sum(float(v) for v in q.weights) / x[k]
                                )
                                for q in J
                            )
                            - Rr * s
                        )
                        U = s * x[k] / -np.expm1(-s * x[k])
                    top += -sum(w[i] * np.log(th[i] * D[i]) for i in al) + max(
                        0, N * np.log(U * N / kap) - N
                    )
                    note("up " + kind, top - L)
            if kind == "G" and s < 0:
                al_ = -s
                for B in first[:4] + late[:2]:
                    for j, wj in zip(B.units, B.weights):
                        J = [q for q in first if min(x[q.units]) > e[j]]
                        if not J:
                            continue
                        al, th, least = shares({q.units[0] for q in J}, B)
                        NJ = sum(w[q.units[0]] for q in J)
                        Rr = sum(
                            w[q.units[0]] * (min(x[q.units]) - e[j]) for q in J
                        )
                        kap = least * float(wj) / D[j] * -np.expm1(-al_ * D[j])
                        top = (
                            sum(
                                w[q.units[0]]
                                * np.log(sum(float(v) for v in q.weights))
                                for q in J
                            )
                            - Rr * al_
                            - sum(w[i] * np.log(th[i] * D[i]) for i in al)
                            + NJ * np.log(al_ * NJ / kap)
                            - NJ
                        )
                        note("down G", top - L)
            if kind == "W" and s <= 1:
                zero = [j for j in range(n) if e[j] == 0]
                for j in zero:
                    note(
                        "from 0, s<1",
                        G[j] - t * Bx[j] * (1 - s) + 1e-9 * t * Bx[j],
                    )
                ro = e / x
                note(
                    "h limits are enough, s<1",
                    np.min((Be - s * (ro) * Bx) / Bx) + 1e-12,
                )
print({k: (float("%.3g" % v), seen[k]) for k, v in worst.items()})
# the example with no highest point
for s in (3, 1, 0.3, 0.1, 0.01, 1e-3, 1e-5):
    v = 1
    loss = 2 * (1 - 0.5**s) / s + 2 * (10**s - 1) / s
    print(s, round(2 * np.log(2 / loss) - 2, 6), end=" ")
