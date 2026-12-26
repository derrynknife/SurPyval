"""Theorem 26 (destructive tests, Weibull or LogLogistic response) by numbers.

A trial, not a proof. The likelihood is written here from the definition and
uses nothing of the package. With the ratio tau of the path's values at the
last and first time held, the log-likelihood is that of one sample with a
scale and a shape, which is concave; so its best value P(tau) is found
reliably, and the whole search is over the one number tau in (0, 1).
P(0) and P(1) are the limits with a path that is 0 at the last (first) time.

    python trial_26.py SEED SETS
"""

import sys
from collections import Counter

import mpmath as mp
import numpy as np
from scipy.optimize import linprog


def terms(fam, w, c):
    """Value, first and second derivative in W of one row, less log b."""
    if fam == "W":
        e = np.exp(np.clip(w, -700, 700))
        r = np.exp(-e) / np.where(e > 0, -np.expm1(-e), 1.0)
        v = np.where(c == 0, w - e, np.where(c == 1, -e, 0.0))
        lo = np.where(e > 1e-300, np.log(-np.expm1(-np.maximum(e, 1e-300))), w)
        v = np.where(c == -1, lo, v)
        g = np.where(c == 0, 1 - e, np.where(c == 1, -e, e * r))
        g = np.where((c == -1) & (e < 1e-12), 1.0, g)
        h = np.where(c == -1, e * r * (1 - e - e * r), -e)
        return v, g, np.where((c == -1) & (e < 1e-6), -e / 2, h)
    q = 1 / (1 + np.exp(-np.clip(w, -700, 700)))
    l1 = np.logaddexp(0, w)
    v = np.where(c == 0, w - 2 * l1, np.where(c == 1, -l1, w - l1))
    g = np.where(c == 0, 1 - 2 * q, np.where(c == 1, -q, 1 - q))
    return v, g, np.where(c == 0, 2.0, 1.0) * -q * (1 - q)


def one(fam, ly, la, c, n):
    """Best of sum over (p, b) with W = p + b (ly - la): value, p, b."""
    z = ly - la
    ex = c == 0
    N = n[ex].sum()
    const = -(n * ly)[ex].sum()
    mid = np.average(z[ex], weights=n[ex])
    z = z - mid

    def f(p, b):
        v, g, h = terms(fam, p + b * z, c)
        return (
            (n * v).sum() + N * np.log(b),
            np.array([(n * g).sum(), (n * g * z).sum() + N / b]),
            np.array(
                [
                    [(n * h).sum(), (n * h * z).sum()],
                    [(n * h * z).sum(), (n * h * z * z).sum() - N / b**2],
                ]
            ),
        )

    p, b = 0.0, 1 / max(np.ptp(z), 1e-3)
    v, g, H = f(p, b)
    for _ in range(500):
        try:
            d = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            d = g
        if not np.isfinite(d).all() or d @ g <= 0:
            d = g
        t = 1.0 if b + d[1] > 0 else -0.9 * b / d[1]
        dec = d @ g
        if dec < 1e-14:
            break
        while t > 1e-16:
            nv, ng, nH = f(p + t * d[0], b + t * d[1])
            if nv >= v + 1e-4 * t * dec:
                break
            t /= 2
        else:
            break
        p, b, v, g, H = p + t * d[0], b + t * d[1], nv, ng, nH
    return v + const, p - b * mid, b, dec


def path(t, tau):
    a, z = t.min(), t.max()
    return ((1 - tau) * (z - t) + tau * (t - a)) / (z - a)


def limit(fam, t, y, c, n, end):
    k = t != end
    al = np.abs(t - end)[k]
    v, p, b, dec = one(fam, np.log(y[k]), np.log(al), c[k], n[k])
    al = al * np.exp(-p / b)
    _, g, _ = terms(fam, b * np.log(y[k] / al), c[k])
    return v, b, (n[k] * g * -b / al).sum(), al, dec


def full(fam, t, y, c, n, tau, tau1=None):
    al = path(t, tau) if tau1 is None else path_near(t, tau1)
    return one(fam, np.log(y), np.log(al), c, n)[0]


def path_near(t, eps):
    """Path that is eps (>0) at the last (eps<0: first) time, 1 opposite."""
    a, z = t.min(), t.max()
    s = (z - t) / (z - a) if eps > 0 else (t - a) / (z - a)
    return s + abs(eps) * (1 - s)


def best(fam, t, y, c, n):
    es = np.concatenate(
        [10.0 ** np.arange(-13, -2, 0.5), np.linspace(0.01, 1, 60)]
    )
    grid = np.concatenate([es, -es])
    va = np.array([full(fam, t, y, c, n, 0, e) for e in grid])
    i = va.argmax()
    # refine on the same side
    s = np.sign(grid[i])
    j = i % len(es)
    lo, hi = np.log(es[max(j - 1, 0)]), np.log(es[min(j + 1, len(es) - 1)])
    b, at = va[i], grid[i]
    for _ in range(40):
        m1, m2 = lo + (hi - lo) * 0.382, lo + (hi - lo) * 0.618
        f1 = full(fam, t, y, c, n, 0, s * np.exp(m1))
        f2 = full(fam, t, y, c, n, 0, s * np.exp(m2))
        if f1 > b:
            b, at = f1, s * np.exp(m1)
        if f2 > b:
            b, at = f2, s * np.exp(m2)
        if f1 > f2:
            hi = m2
        else:
            lo = m1
    return b, at, va, grid


def explained(t, y, c):
    a = np.stack([path(t, 0), path(t, 1)], 1)
    ub = np.concatenate([-a[c == 1], a[c == -1]])
    bu = np.concatenate([-y[c == 1], y[c == -1]])
    r = linprog(
        [0, 0],
        A_ub=ub if len(ub) else None,
        b_ub=bu if len(ub) else None,
        A_eq=a[c == 0],
        b_eq=y[c == 0],
        bounds=[(0, None)] * 2,
    )
    return r.status == 0


def turns(t, c):
    e = np.unique(t[c == 0])
    if len(e) > 1:
        return False
    s = np.sign(t - e[0]) * c
    s = s[t != e[0]]
    return (s > 0).all() or (s < 0).all()


def row(fam, w, c):
    """One row's log-likelihood (less log b) in many digits."""
    if fam == "W":
        e = mp.exp(w)
        return w - e if c == 0 else -e if c == 1 else mp.log1p(-mp.exp(-e))
    if c == 1:
        return -mp.log1p(mp.exp(w))
    return (-mp.log1p(mp.exp(w)) if c == 0 else 0) - mp.log1p(mp.exp(-w))


def lift_gains(fam, t, y, c, n, e, b, al):
    """Whether some small lift of the path that is 0 at e gains."""
    k = t != e
    for j in (3, 5, 10, 20, 80, 320, 1280):
        with mp.workdps(2 * j + 40):
            eps, h = mp.mpf(10) ** -j, mp.mpf(float(b))
            d = mp.mpf(0)
            for yi, ci, ni, ai in zip(y[k], c[k], n[k], al):
                yi, ai = mp.mpf(float(yi)), mp.mpf(float(ai))
                d += float(ni) * (
                    row(fam, h * mp.log(yi / (ai + eps)), ci)
                    - row(fam, h * mp.log(yi / ai), ci)
                )
            for yi, ni in zip(y[~k], n[~k]):
                d += float(ni) * row(fam, h * mp.log(float(yi) / eps), -1)
            if d > 0:
                return True
    return False


def slope_up(fam, w, c):
    """Sign of a censored row's slope in W, in many digits."""
    with mp.workdps(60):
        h = mp.mpf(10) ** -20
        with mp.workdps(4000 if abs(w) > 6 else 80):
            w = mp.mpf(float(w))
            return mp.sign(row(fam, w + h, c) - row(fam, w - h, c))


def main(seed, sets):
    rng = np.random.default_rng(seed)
    out, bad, low = Counter(), [], Counter()
    for k in range(sets):
        fam = "WL"[k % 2]
        T = int(rng.integers(2, 6))
        times = np.sort(rng.choice(np.arange(1, 12), T, replace=False)) * 1.0
        per = rng.integers(1, 5, T)
        t = np.repeat(times, per)
        shape = float(rng.choice([0.5, 0.8, 1.5, 4.0]))
        sl = rng.choice([-1.0, 1.0]) * rng.uniform(0.3, 1.0)
        mu = np.maximum(10 * path(t, 0.5 + sl / 2), 0.3)
        w = (
            np.log(rng.exponential(size=len(t)))
            if fam == "W"
            else (rng.logistic(size=len(t)))
        )
        y = np.round(np.maximum(mu * np.exp(w / shape), 0.01), 2)
        c = rng.choice([0, 0, 0, 1, -1], len(t))
        kind = rng.integers(0, 4)
        if kind in (1, 3):
            c[t == times[-1]] = -1
        if kind in (2, 3):
            c[t == times[0]] = -1
        if kind == 3 and rng.random() < 0.3:
            c[t == times[1]] = 0
        n = np.ones(len(t))
        if rng.random() < 0.4:
            n = rng.choice([0.3, 1.0, 2.5, 7.0], len(t))
        if not (c == 0).any():
            continue
        tag = fam
        if turns(t, c):
            # a small turn must raise the value from any path
            out[tag, "b"] += 1
            e0 = t[c == 0][0]
            s = 1.0 if ((np.sign(t - e0) * c) >= 0).all() else -1.0
            al = np.exp(rng.normal(1, 1)) * path(t, rng.uniform(0.05, 0.95))
            b = np.exp(rng.normal())
            # every row off that point must gain by the turn, and one does
            w = np.clip(b * np.log(y / al), -9, 9)
            g = np.array(
                [
                    slope_up(fam, wi, ci) * -s * np.sign(ti - e0)
                    for wi, ci, ti in zip(w, c, t)
                    if ti != e0
                ]
            )
            if not (g > 0).all():
                bad.append(("b", k, g))
            continue
        if explained(t, y, c):
            out[tag, "a"] += 1
            continue
        ends = [e for e in (times[0], times[-1]) if (c[t == e] == -1).all()]
        L, at, va, grid = best(fam, t, y, c, n)
        if not ends:
            out[tag, "c"] += 1
            # values fall away at both edges, on and on
            for q in (1, -1):
                f = [
                    full(fam, t, y, c, n, 0, q * 10.0**-j)
                    for j in (13, 50, 150, 300)
                ]
                if not (np.diff(f) < 0).all() or f[-1] > L - 1:
                    bad.append(("c", k, L, at, f))
            continue
        lim = [limit(fam, t, y, c, n, e) for e in ends]
        for e, m in zip(ends, lim):
            q = 1 if e == times[-1] else -1
            f = [full(fam, t, y, c, n, 0, q * 10.0**-j) for j in (13, 300)]
            if abs(f[1] - m[0]) > 1e-3 and not (
                f[0] < f[1] < m[0] and m[1] < 0.05
            ):
                bad.append(("M", k, f, m[:3]))
            if m[4] > 1e-9:
                bad.append(("not reached", k, m))
        M = max(m[0] for m in lim)
        top = max(lim, key=lambda m: m[0])
        has = L > M + 1e-9 * (1 + abs(M))
        easy = fam == "W" or top[1] > 1
        key = (
            tag,
            f"T{min(T, 4)}",
            f"ends{len(ends)}",
            "b>1" if easy else "b<=1",
            "D>0" if top[2] > 0 else "D<=0",
            "best" if has else "none",
        )
        out[key] += 1
        if top[2] <= 0 and has:
            print("D<=0 and best:", k, L - M, top[:3], at, t, y, c, n)
        if easy and top[2] > 0 and not has:
            # too little for double precision: many digits instead
            i = [m is top for m in lim].index(True)
            if lift_gains(fam, t, y, c, n, ends[i], top[1], top[3]):
                out["(e): the gain shows in many digits only"] += 1
            else:
                bad.append(("e", k, key, L - M, top[1:3]))
        if (
            T == 3
            and min(m[2] for m in lim) <= 0
            and L > M + 1e-9 * (1 + abs(M))
        ):
            bad.append(("f", k, key, L - M, top[2]))
    for q in sorted(out, key=str):
        print(out[q], *([q] if isinstance(q, str) else q))
    print("against the theorem:", len(bad))
    for q in bad[:15]:
        print("  ", q)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
