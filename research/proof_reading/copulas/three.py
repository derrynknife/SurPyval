"""Three series, margins held: as two.py. The likelihood is by the generator
and its derivatives, worked out here by hand, in long doubles.
python three.py FAMILY SEED COUNT SECONDS"""

import sys, time, itertools, warnings
import numpy as np
from surpyval.multivariate.parametric.copula import (
    _proof_nd as P,
    archimedean_nd as A,
    _existence as X,
)

warnings.simplefilter("ignore")
np.seterr(all="ignore")
L = np.longdouble


# each: s=psi^-1(u), log|ds/du|, and log|psi^(k)|(T), k=0..3
def gen(name, t):
    if name == "Clayton":
        return (
            lambda u: np.expm1(-t * np.log(u)) / t,
            lambda u: -(1 + t) * np.log(u),
            lambda T, k: (-1 / t - k) * np.log1p(t * T)
            + sum(np.log1p(i * t) for i in range(1, k)),
        )
    if name == "Gumbel":

        def d(T, k):
            a = T ** (1 / t)
            r = 1 / t
            if k == 0:
                return -a
            # psi'=-r a/T e^-a ; polynomials by hand
            p = {
                1: r * a,
                2: r * a * (1 - r + r * a),
                3: r
                * a
                * ((1 - r) * (2 - r) + 3 * r * (1 - r) * a + r * r * a * a),
            }[k]
            return -a + np.log(p) - k * np.log(T)

        return (
            lambda u: (-np.log(u)) ** t,
            lambda u: np.log(t) + (t - 1) * np.log(-np.log(u)) - np.log(u),
            d,
        )
    if name == "Joe":
        r = 1 / t

        def d(T, k):
            q = -np.expm1(-T)
            p = np.exp(-T)
            if k == 0:
                return np.log(-np.expm1(r * np.log(q)))
            # -psi' = r p q^(r-1)
            v = {
                1: r * p * q ** (r - 1),
                2: r * p * q ** (r - 2) * (q + (1 - r) * p),
                3: r
                * p
                * q ** (r - 3)
                * (q * q + 3 * (1 - r) * p * q + (1 - r) * (2 - r) * p * p),
            }[k]
            return np.log(v)

        return (
            lambda u: -np.log1p(-np.exp(t * np.log1p(-u))),
            lambda u: np.log(t)
            + (t - 1) * np.log1p(-u)
            - np.log1p(-np.exp(t * np.log1p(-u))),
            d,
        )
    G = -np.expm1(-t)

    def d(T, k):
        p = G * np.exp(-T)
        q = np.exp(-t) - G * np.expm1(-T)  # 1-p
        v = {
            0: -np.log(q) / t,
            1: p / q / t,
            2: p / q**2 / t,
            3: p * (1 + p) / q**3 / t,
        }[k]
        return np.log(v)

    return (
        lambda u: np.log1p(-np.exp(-t)) - np.log1p(-np.exp(-t * u)),
        lambda u: np.log(t) - t * u - np.log(-np.expm1(-t * u)),
        d,
    )


INDEP = {"Clayton": 0, "Frank": 0, "Gumbel": 1, "Joe": 1}


def ll(name, t, rows):
    t0 = INDEP[name]
    if t - t0 < 1e-6:
        return sum(
            n * np.log(np.prod([1.0 if a == b else b - a for a, b in r]))
            for r, n in rows
        )
    s, j, d = gen(name, L(t))
    tot = L(0)
    for r, n in rows:
        seen = [L(a) for a, b in r if a == b]
        rest = [(L(a), L(b)) for a, b in r if a != b]
        k = len(seen)
        T0 = sum((s(u) for u in seen), L(0))
        terms = []
        sg = []
        for ch in itertools.product((0, 1), repeat=len(rest)):
            T = T0
            ok = True
            q = 1
            for c, (a, b) in zip(ch, rest):
                e = (b, a)[c]
                q *= (1, -1)[c]
                if e <= 0:
                    ok = False
                    break
                if e < 1:
                    T = T + s(e)
            if ok:
                terms.append(d(T, k) if (T > 0 or k == 0) else L(0))
                sg.append(q)
        m = max(terms)
        v = sum(q * np.exp(x - m) for q, x in zip(sg, terms))
        tot += n * (m + np.log(v) + sum((j(u) for u in seen), L(0)))
    return float(tot)


def dims(rows):
    out = []
    N = len(rows)
    for k in range(3):
        lo = np.array([r[k][0] for r, _ in rows])
        hi = np.array([r[k][1] for r, _ in rows])
        ex = lo == hi
        c = np.where(ex, 0, np.where(lo <= 0, -1, np.where(hi >= 1, 1, 2)))
        u = np.where(c == 1, lo, hi)
        out.append(
            dict(
                c=c,
                u=u,
                ulo=np.where(c == 2, lo, u),
                uhi=np.where(c == 2, hi, u),
                ul=0 * u,
                ur=0 * u + 1,
                has_trunc=False,
                logf=0 * u,
            )
        )
    return out, np.array([n for _, n in rows], float)


def sample(rng):
    n = int(rng.choice([1, 2, 3, 5]))
    mode = rng.integers(4)
    w = rng.uniform(0, 2)
    z = rng.logistic(size=(n, 1)) * w + rng.logistic(size=(n, 3)) * rng.choice(
        [0.05, 0.5, 1]
    )
    U = 1 / (1 + np.exp(z))
    U = np.clip(U, 0.003, 0.997)
    if mode == 1:
        U = np.clip(np.round(U, 1), 0.1, 0.9)
    if mode == 2:
        U = np.clip(np.round(4 * U) / 4, 0.25, 0.75)
    if mode == 3 and rng.random() < 0.5:
        U[:] = U[:, :1]
    cens = rng.choice([0, 0.3, 0.7])
    rows = []
    for i in range(n):
        r = []
        for u in U[i]:
            u = float(u)
            if rng.random() >= cens:
                r.append((u, u))
                continue
            q = rng.integers(3)
            r.append(
                (u, 1.0)
                if q == 0
                else (
                    (0.0, u)
                    if q == 1
                    else (u, u + (1 - u) * float(rng.uniform(0.2, 0.9)))
                )
            )
        rows.append((r, int(rng.choice([1, 1, 2, 4]))))
    return rows


def power(rows):
    S = 0
    for r, n in rows:
        lo = max(a for a, _ in r)
        hi = min(b for _, b in r)
        k = sum(a == b for a, b in r)
        if lo > hi + 1e-12:
            return None
        S += n * (k - 1) if k else (-n if hi - lo <= 1e-12 else 0)
    return S


def main(name, seed, count, secs):
    rng = np.random.default_rng([seed, 3])
    fam = A.for_axes(name, 3)
    t0 = time.time()
    st = dict(n=0, proven=0, no=0, moved=0, exT=0, exN=0)
    base = INDEP[name]
    g = base + np.r_[0, np.geomspace(1e-3, 60, 70)]
    while st["n"] < count and time.time() - t0 < secs:
        rows = sample(rng)
        d, w = dims(rows)
        st["n"] += 1
        f = lambda t: (lambda v: v if np.isfinite(v) else -np.inf)(
            ll(name, t, rows)
        )
        y = np.array([f(t) for t in g])
        found = []
        for k in np.argsort(-y)[:2]:
            a, b = g[max(k - 1, 0)], g[min(k + 1, len(g) - 1)]
            for _ in range(8):
                z = np.linspace(a, b, 7)
                v = [f(t) for t in z]
                j = int(np.argmax(v))
                a, b = z[max(j - 1, 0)], z[min(j + 1, 6)]
            found.append((v[j], z[j]))
        top, at = max(found)
        S = power(rows)
        way = P.runs_off(P.groups_of(d, w))
        ex = X.copula_stage(fam, d, w, np.array([max(at, 1e-9)])).exists
        if ex is True and S is not None and S > 0:
            print("EXISTS-BUT-UNBOUNDED", name, rows)
        if ex is False and (S is None or S < 0):
            print("NONE-BUT-EXISTS", name, rows)
        if (
            ex is False
            and S == 0
            and top > y[-1] + 1e-7
            and 1 < np.argmax(y) < len(y) - 3
        ):
            print("NONE-BUT-PEAK", name, rows, top, at)
        st["exT"] += ex is True
        st["exN"] += ex is None
        if way:
            st["no"] += 1
            continue
        for drop in (0, 1.5e-6, 1e-4):
            t = at
            if drop:
                s = rng.choice([-1, 1])
                b = None
                for e in np.geomspace(1e-7, 30, 40):
                    if at + s * e < base + 1e-5:
                        break
                    if f(at + s * e) < top - drop:
                        b = at + s * e
                        break
                if b is None:
                    continue
                a = at
                for _ in range(30):
                    c = (a + b) / 2
                    if f(c) < top - drop:
                        b = c
                    else:
                        a = c
                t = b
                st["moved"] += 1
            pr = P.prove(fam, d, w, float(max(t, base + 1e-12)), times=50.0)
            if pr.short_by is None:
                continue
            st["proven"] += not drop
            v = f(pr.theta)
            if top > v + pr.short_by + 5e-9 * (1 + abs(top)):
                print("FALSE", name, drop, rows, "top", top, at, "said", pr, v)
    print(name, seed, st, round(time.time() - t0, 1))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
