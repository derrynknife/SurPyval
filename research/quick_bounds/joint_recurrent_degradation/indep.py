"""The right ends, by a profile of my own: nothing of surpyval._likelihood_ratio but the likelihood it is given.

For a value v of psi, D(v) = 2 (least nll with psi = v, less the least of all).
An end is where D crosses the critical value, walked out from the estimate.
"""

import sys, os, pickle, warnings, time

sys.path.insert(0, os.path.dirname(__file__))
warnings.simplefilter("ignore")
import numpy as np
from scipy.optimize import minimize, brentq
from scipy.stats import chi2, norm
import today
from cases import CASES


class Prof:
    def __init__(s, region, psi, seed):
        s.r = region
        s.f = region.neg_ll
        p = np.array(region.params, float)
        s.free = [j for j in range(p.size) if j not in region._held_idx]
        s.p = p
        s.lo = np.array(
            [-np.inf if b[0] is None else b[0] for b in region._bounds], float
        )
        s.hi = np.array(
            [np.inf if b[1] is None else b[1] for b in region._bounds], float
        )
        c = region.hess_inv
        sd = np.full(p.size, np.nan)
        if c is not None:
            with np.errstate(all="ignore"):
                sd = np.sqrt(np.diag(c))
        sd = np.where(
            np.isfinite(sd) & (sd > 0), sd, np.maximum(np.abs(p) * 0.3, 0.05)
        )
        s.sd = sd
        # positive ones well off 0 on the log scale
        s.log = (
            (s.lo == 0)
            & (p > 1e-4 * np.maximum(sd, 1e-12))
            & (p > 1e-6)
            & np.isinf(s.hi)
        )
        s.scale = np.where(
            s.log, np.minimum(sd / np.maximum(p, 1e-300), 1.0), sd
        )
        s.name = psi if isinstance(psi, str) else None
        s.idx = region.names.index(psi) if s.name else None
        s.psi = (lambda t: t[s.idx]) if s.name else psi
        s.rng = np.random.default_rng([2521, seed])
        s.n = 0
        s.best = s.nll(s.z0())
        # the least of all, polished
        r = s.mini(
            lambda z: s.nll(z),
            [s.z0()]
            + [
                s.z0() + s.rng.normal(size=len(s.free)) * 0.3 for _ in range(4)
            ],
        )
        s.zhat = r[1] if r[0] < s.best else s.z0()
        s.best = min(s.best, r[0])

    def z0(s):
        return np.zeros(len(s.free))

    def theta(s, z):
        t = s.p.copy()
        for k, j in enumerate(s.free):
            t[j] = (
                s.p[j] * np.exp(min(z[k] * s.scale[j], 600))
                if s.log[j]
                else np.clip(s.p[j] + z[k] * s.scale[j], s.lo[j], s.hi[j])
            )
        return t

    def nll(s, z):
        s.n += 1
        with np.errstate(all="ignore"):
            try:
                v = float(s.f(s.theta(z)))
            except Exception:
                v = np.inf
        return v if np.isfinite(v) else 1e12

    def mini(s, f, starts, polish=True):
        best = (np.inf, None)
        for z in starts:
            q = minimize(
                f,
                z,
                method="Nelder-Mead",
                options=dict(
                    maxiter=250 * len(z),
                    xatol=1e-7,
                    fatol=1e-10,
                    adaptive=len(z) > 4,
                    initial_simplex=(
                        np.vstack([z, z + np.eye(len(z)) * 0.25])
                        if len(z)
                        else None
                    ),
                ),
            )
            if q.fun < best[0]:
                best = (float(q.fun), q.x)
        if polish and best[1] is not None:
            for _ in range(6):
                old = best[0]
                for m in ("BFGS", "Nelder-Mead"):
                    q = minimize(
                        f,
                        best[1],
                        method=m,
                        options=(
                            dict(maxiter=300)
                            if m == "BFGS"
                            else dict(
                                maxiter=250 * len(best[1]),
                                xatol=1e-8,
                                fatol=1e-11,
                            )
                        ),
                    )
                    if q.fun < best[0]:
                        best = (float(q.fun), q.x)
                if old - best[0] < 1e-9:
                    break
        return best

    def dev(s, v, starts):
        """the profile deviance of a parameter's value, and where"""
        k = s.free.index(s.idx)
        j = s.idx
        others = [i for i in range(len(s.free)) if i != k]

        def full(y):
            z = np.zeros(len(s.free))
            z[others] = y
            return z

        def f(y):
            s.n += 1
            t = s.theta(full(y))
            t[j] = v
            with np.errstate(all="ignore"):
                try:
                    w = float(s.f(t))
                except Exception:
                    w = np.inf
            return w if np.isfinite(w) else 1e12

        if not others:
            return 2 * (f(np.zeros(0)) - s.best), np.zeros(0)
        b = s.mini(f, starts)
        return 2 * (b[0] - s.best), b[1]

    def param_end(s, crit, way):
        k = s.free.index(s.idx)
        j = s.idx
        est = s.theta(s.zhat)[j]
        edge = s.hi[j] if way > 0 else s.lo[j]
        y = np.delete(s.zhat, k)
        step = s.sd[j] if s.log[j] == False else None
        v0 = est
        path = []
        g = (
            (lambda u: est * np.exp(way * u * s.scale[j]))
            if s.log[j]
            else (lambda u: est + way * u * s.scale[j])
        )
        u, du = 0.0, 0.5
        while u < 400:
            u1 = u + du
            v = g(u1)
            atedge = (way > 0 and v >= edge) or (way < 0 and v <= edge)
            if atedge:
                v = edge
            y2 = 2 * y - path[-1][2] if path else y
            d, yn = s.dev(v, [y, y2])
            path.append((v, d, y.copy()))
            y = yn
            if d > crit:
                a = path[-2][0] if len(path) > 1 else est
                st = [y]

                def h(w):
                    q, yy = s.dev(
                        w, [st[0]] + ([path[-2][2]] if len(path) > 1 else [])
                    )
                    return q - crit

                if h(a) > 0:
                    return a, "crossing before the step"
                return (
                    brentq(h, a, v, rtol=1e-9, xtol=1e-13 * max(1, abs(v))),
                    "crossing",
                )
            if atedge:
                return edge, "edge, deviance %.4g" % d
            u = u1
            du = min(du * 1.4, 40)
        return v, "open at deviance %.5g" % d

    def func_end(s, crit, way):
        """the furthest psi in the region: penalty climbs then SLSQP, from many starts"""

        def ps(z):
            with np.errstate(all="ignore"):
                try:
                    v = float(s.psi(s.theta(z)))
                except Exception:
                    v = np.nan
            return v

        d = lambda z: 2 * (s.nll(z) - s.best)
        out = []
        n = len(s.free)
        h = ps(s.zhat)

        def edge(z, w):
            """back to the boundary of the region along the line from the estimate"""
            if d(z) <= crit:
                return z
            lo, hi = 0.0, 1.0
            for _ in range(60):
                m = (lo + hi) / 2
                if d(s.zhat + m * (z - s.zhat)) <= crit:
                    lo = m
                else:
                    hi = m
            return s.zhat + lo * (z - s.zhat)

        dirs = [v for v in np.vstack([np.eye(n), -np.eye(n)])] + [
            s.rng.normal(size=n) for _ in range(10)
        ]
        cand = []
        for v in dirs:
            v = v / np.linalg.norm(v)
            t = 1.0
            while d(s.zhat + t * v) <= crit and t < 200:
                t *= 2
            z = edge(s.zhat + t * v, None)
            q = ps(z)
            if np.isfinite(q):
                cand.append((way * q, z))
        cand.sort(key=lambda c: -c[0])
        best = (way * h, s.zhat)
        for q, z in cand[:6]:
            for mu in (1.0, 0.1, 0.01, 1e-3):
                # a barrier on the inside, in units of the spread of psi
                size = max(abs(q - way * h), 1e-9)
                f = lambda y: (
                    1e6
                    if (dd := d(y)) >= crit or not np.isfinite(pp := ps(y))
                    else (
                        -(way * pp) / size - mu * np.log(1 - dd / crit)
                        if dd < crit
                        else 1e6
                    )
                )
                z = (
                    s.zhat + (z - s.zhat) * 0.999
                    if d(z) >= crit * 0.9999
                    else z
                )
                r = minimize(
                    f,
                    z,
                    method="Nelder-Mead",
                    options=dict(maxiter=300 * n, xatol=1e-8, fatol=1e-11),
                )
                z = r.x
            for _ in range(3):
                try:
                    r = minimize(
                        lambda y: -way * ps(y) / size,
                        z,
                        method="SLSQP",
                        constraints=[
                            dict(type="ineq", fun=lambda y: crit - d(y))
                        ],
                        options=dict(maxiter=200, ftol=1e-13),
                    )
                    y = edge(r.x, None)
                except Exception:
                    break
                if np.isfinite(ps(y)) and way * ps(y) > way * ps(z):
                    z = y
                else:
                    break
            if way * ps(z) > best[0]:
                best = (way * ps(z), z)
            out.append(way * ps(z))
        return (
            way * best[0],
            "best of %s" % np.round(sorted(out, reverse=True)[:4], 6).tolist(),
        )


def crit_of(alpha, bound):
    return (
        chi2.ppf(1 - alpha, 1)
        if bound == "two-sided"
        else norm.ppf(1 - alpha) ** 2
    )


if __name__ == "__main__":
    path, i, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ids = [int(v) for v in sys.argv[4:]]
    R = []
    for c in [c for c in CASES if (not ids and c[0] < 100) or c[0] in ids][
        i::n
    ]:
        rec, calls = today.run(c, 300)
        for q, (k, region, psi) in enumerate(calls[:1]):
            t = time.time()
            crit = crit_of(k["alpha"], k["bound"])
            P = Prof(region, psi, c[0])
            E = []
            ways = [
                w
                for w, b in ((-1, "lower"), (1, "upper"))
                if k["bound"] in (b, "two-sided")
            ]
            for w in ways:
                e = P.param_end(crit, w) if P.name else P.func_end(crit, w)
                E.append(e)
            better = float(region.neg_ll(region.params)) - P.best
            R.append(
                dict(
                    case=c,
                    call=q,
                    today=k["ends"],
                    indep=E,
                    crit=crit,
                    better=better,
                    n=P.n,
                    sec=time.time() - t,
                    warn=rec["warn"],
                )
            )
            pickle.dump(R, open(path, "wb"))
            print(
                c[0],
                c[1],
                c[2],
                c[3][:1],
                c[4],
                c[5],
                "| today",
                k["ends"],
                "| mine",
                [(float("%.10g" % a), b) for a, b in E],
                "better fit %.1e" % better,
                "%.0fs" % (time.time() - t),
                flush=True,
            )
